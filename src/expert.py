"""
python -m src.expert --out data/expert_r0.jsonl --n_games 1500
re-running the same command resumes: games already in --out are skipped
"""
import argparse
import json
import os
import re

from .env import make_env, task_type


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["gamefile"])
                except (json.JSONDecodeError, KeyError):
                    pass  # half-written last line from a crash
    return done


def collect(out, split="train", n_games=None, batch_size=8, max_steps=100, keep_unfinished=True, log=print):
    env, total = make_env(split, batch_size, max_episode_steps=max_steps)
    n_games = min(n_games or total, total)
    done = load_done(out)
    log(f"{len(done)} games already in {out}")
    attempts = 0
    with open(out, "a") as f:
        while len(done) < n_games and attempts < 3 * total:
            obs, info = env.reset()
            B = len(obs)
            attempts += B
            cur = []
            for b in range(B):
                gf = info["extra.gamefile"][b]
                skip = gf in done
                cur.append({"gamefile": gf, "type": task_type(gf),
                            "task": re.search(r"Your task is to: (.*)", obs[b]).group(1).strip(),
                            "first_obs": obs[b], "obs": obs[b], "steps": [], "won": False,
                            "done": skip, "skip": skip})
            for t in range(max_steps):
                active = [b for b in range(B) if not cur[b]["done"]]
                if not active:
                    break
                actions = ["look"] * B
                stepping = []
                for b in active:
                    plan = info["extra.expert_plan"][b]
                    if not plan:
                        cur[b]["done"] = True
                        continue
                    g = cur[b]
                    actions[b] = plan[0]
                    g["steps"].append({"obs": g["obs"],
                                       "valid": [c for c in info["admissible_commands"][b] if c != "help"],
                                       "action": plan[0]})
                    stepping.append(b)
                obs, _, dones, info = env.step(actions)
                for b in stepping:
                    g = cur[b]
                    g["steps"][-1]["next_obs"] = obs[b]
                    g["obs"] = obs[b]
                    g["won"] = bool(info["won"][b])
                    if dones[b] or g["won"]:
                        g["done"] = True
            for g in cur:
                if g["skip"] or g["gamefile"] in done or len(done) >= n_games:
                    continue
                done.add(g["gamefile"])
                if not g["won"] and not keep_unfinished:
                    continue
                f.write(json.dumps({k: g[k] for k in ["gamefile", "type", "task", "won", "first_obs", "steps"]}) + "\n")
                f.flush()
                if len(done) % 100 == 0:
                    log(f"{len(done)}/{n_games} games")
    return len(done)


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="train", choices=["train", "seen", "unseen"])
    p.add_argument("--n_games", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_steps", type=int, default=100)
    p.add_argument("--drop_unfinished", action="store_true")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    collect(args.out, args.split, args.n_games, args.batch_size, args.max_steps, not args.drop_unfinished)

    games = [json.loads(line) for line in open(args.out)]
    steps = sum(len(g["steps"]) for g in games)
    won = sum(g["won"] for g in games)
    print(f"{args.out}: {len(games)} games ({won} won), {steps} steps")


if __name__ == "__main__":
    main()
