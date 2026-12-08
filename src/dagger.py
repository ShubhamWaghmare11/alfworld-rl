"""
python -m src.dagger --model checkpoints/sft_r0_k10/epoch2 --out data/dagger_r1.jsonl --n_games 1000 --history_k 10
re-running resumes: games already in --out are skipped

the model plays, the expert labels every state the model reaches. "action" is what the model did
(the game moves on with it), "expert" is what the expert would have done there (the training target).
"""
import argparse
import json
import os
import re

from .env import make_env, task_type
from .expert import load_done
from .parsing import parse_action
from .prompts import make_messages


def patch_expert():
    # the handcoded expert can raise when the model has put the game in a state it doesn't handle
    # (e.g. target object placed in the wrong receptacle). treat that as "no label" instead of crashing.
    from alfworld.agents.environment import alfred_tw_env as m
    orig = m.AlfredExpert._gather_infos

    def safe(self):
        try:
            orig(self)
        except Exception:
            self.state["extra.expert_plan"] = []

    m.AlfredExpert._gather_infos = safe


def collect(policy_batch, out, n_games, batch_size=16, max_steps=50, k=10, log=print):
    patch_expert()
    env, total = make_env("train", batch_size, max_episode_steps=max_steps)
    n_games = min(n_games, total)
    done = load_done(out)
    log(f"{len(done)} games already in {out}")
    attempts = 0
    with open(out, "a") as f:
        while len(done) < n_games and attempts < 3 * total:
            obs, info = env.reset()
            B = len(obs)
            attempts += B
            games = []
            for b in range(B):
                gf = info["extra.gamefile"][b]
                skip = gf in done
                games.append({"gamefile": gf, "type": task_type(gf),
                              "task": re.search(r"Your task is to: (.*)", obs[b]).group(1).strip(),
                              "first_obs": obs[b], "obs": obs[b], "history": [], "steps": [], "won": False,
                              "done": skip, "skip": skip})
            for t in range(max_steps):
                active = [b for b in range(B) if not games[b]["done"]]
                if not active:
                    break
                valid = {b: [c for c in info["admissible_commands"][b] if c != "help"] for b in active}
                msgs = [make_messages(games[b]["task"], games[b]["history"], games[b]["obs"], valid[b], t, max_steps, k)
                        for b in active]
                texts = policy_batch(msgs)
                actions = ["look"] * B
                for b, text in zip(active, texts):
                    a, status = parse_action(text, valid[b])
                    plan = info["extra.expert_plan"][b]
                    label = plan[0] if plan and plan[0] in valid[b] else None
                    g = games[b]
                    g["steps"].append({"obs": g["obs"], "valid": valid[b], "action": a or "(no action)",
                                       "status": status, "expert": label})
                    actions[b] = a or "invalid action"
                obs, _, dones, info = env.step(actions)
                for b in active:
                    g = games[b]
                    g["steps"][-1]["next_obs"] = obs[b]
                    g["obs"] = obs[b]
                    g["history"].append((g["steps"][-1]["action"], obs[b]))
                    g["won"] = bool(info["won"][b])
                    if dones[b] or g["won"]:
                        g["done"] = True
            for g in games:
                if g["skip"] or g["gamefile"] in done or len(done) >= n_games:
                    continue
                done.add(g["gamefile"])
                f.write(json.dumps({key: g[key] for key in ["gamefile", "type", "task", "won", "first_obs", "steps"]}) + "\n")
                f.flush()
            log(f"{len(done)}/{n_games} games")
    return len(done)


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers", "random"])
    p.add_argument("--n_games", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--history_k", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.0)
    args = p.parse_args()

    from .policy import load_policy
    policy_batch, backend = load_policy(args.model, args.backend, temperature=args.temperature)
    print("backend:", backend)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    collect(policy_batch, args.out, args.n_games, args.batch_size, args.max_steps, args.history_k)

    games = [json.loads(line) for line in open(args.out)]
    steps = [s for g in games for s in g["steps"]]
    labelled = [s for s in steps if s["expert"]]
    print(f"{args.out}: {len(games)} games, model won {sum(g['won'] for g in games)}, {len(steps)} states, "
          f"{len(labelled)} with an expert label, model disagreed with expert on "
          f"{sum(s['action'] != s['expert'] for s in labelled)}")


if __name__ == "__main__":
    main()
