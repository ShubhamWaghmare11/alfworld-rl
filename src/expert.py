"""
python -m src.expert --out data/expert_r0.jsonl
python -m src.expert --out data/test.jsonl --n_games 20
"""
import argparse
import json
import os
import re

from .env import make_env, task_type


def collect(split="train", n_games=None, batch_size=8, max_steps=50, log=print):
    env, total = make_env(split, batch_size)
    n_games = min(n_games or total, total)
    games, seen, failed = [], set(), 0
    while len(games) + failed < n_games:
        obs, info = env.reset()
        B = len(obs)
        cur = []
        for b in range(B):
            gf = info["extra.gamefile"][b]
            dup = gf in seen
            seen.add(gf)
            cur.append({"gamefile": gf, "type": task_type(gf),
                        "task": re.search(r"Your task is to: (.*)", obs[b]).group(1).strip(),
                        "first_obs": obs[b], "obs": obs[b], "steps": [], "won": False, "done": dup, "skip": dup})
        for t in range(max_steps):
            active = [b for b in range(B) if not cur[b]["done"]]
            if not active:
                break
            actions = ["look"] * B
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
            obs, _, dones, info = env.step(actions)
            for b in active:
                g = cur[b]
                if g["done"]:
                    continue
                g["steps"][-1]["next_obs"] = obs[b]
                g["obs"] = obs[b]
                g["won"] = bool(info["won"][b])
                if dones[b] or g["won"]:
                    g["done"] = True
        for g in cur:
            if g["skip"] or len(games) + failed >= n_games:
                continue
            if not g["won"]:
                failed += 1
                continue
            games.append({k: g[k] for k in ["gamefile", "type", "task", "first_obs", "steps"]})
            if len(games) % 100 == 0:
                log(f"{len(games)} games collected ({failed} expert failures skipped)")
    return games, failed


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="train", choices=["train", "seen", "unseen"])
    p.add_argument("--n_games", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    games, failed = collect(args.split, args.n_games, args.batch_size)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")
    steps = sum(len(g["steps"]) for g in games)
    print(f"saved {len(games)} games, {steps} steps ({steps / max(len(games), 1):.1f}/game), "
          f"{failed} expert failures -> {args.out}")


if __name__ == "__main__":
    main()
