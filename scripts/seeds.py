# python scripts/seeds.py
# all RL runs side by side, mean and std over seeds, steps on shared wins, actions per game
import collections
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.metrics import summarize  # noqa: E402

GROUPS = {"GRPO": ["grpo", "grpo_s1", "grpo_s2"], "GiGPO": ["gigpo", "gigpo_s1", "gigpo_s2"], "GiGPO g=1": ["gigpo_g1"]}
COLS = ["success", "avg_steps", "invalid_rate", "repeat_rate", "location_loops_per_game"]


def load(name):
    games = json.load(open(glob.glob(f"results/**/{name}_0shot.json", recursive=True)[0]))["results"]
    return {g["gamefile"].split("valid_unseen/")[-1]: g for g in games}


runs = {n: load(n) for names in GROUPS.values() for n in names}
stats = {n: summarize(list(r.values())) for n, r in runs.items()}


def line(name, v):
    print(f"{name:16s} {v[0]:8.2%} {v[1]:7.2f} {v[2]:8.3%} {v[3]:8.3%} {v[4]:11.3f}")


print(f"{'run':16s} {'success':>8s} {'steps':>7s} {'invalid':>8s} {'repeat':>8s} {'loops/game':>11s}")
for n in runs:
    line(n, [stats[n][c] for c in COLS])
print("\nover seeds 0, 1, 2 (std with n-1):")
for g in ["GRPO", "GiGPO"]:
    cols = [[stats[n][c] for n in GROUPS[g]] for c in COLS]
    line(g + " mean", [st.mean(c) for c in cols])
    line(g + " std", [st.stdev(c) for c in cols])

both = [k for k in runs["gigpo"] if all(r[k]["won"] for r in runs.values())]
print(f"\nsteps on the {len(both)} games every run won:")
shared = {n: sum(r[k]["steps"] for k in both) / len(both) for n, r in runs.items()}
for n, v in shared.items():
    print(f"  {n:10s} {v:.2f}")
for g in ["GRPO", "GiGPO"]:
    v = [shared[n] for n in GROUPS[g]]
    print(f"  {g} mean {st.mean(v):.2f} std {st.stdev(v):.2f}")

print("\ngames on those where the run in the row is faster / same / slower than the run in the column:")
print(" " * 10 + "".join(f"{b:>14s}" for b in GROUPS["GiGPO"]))
for a in GROUPS["GRPO"] + GROUPS["GiGPO g=1"]:
    cells = []
    for b in GROUPS["GiGPO"]:
        d = [runs[a][k]["steps"] - runs[b][k]["steps"] for k in both]
        cells.append(f"{sum(x < 0 for x in d)}/{sum(x == 0 for x in d)}/{sum(x > 0 for x in d)}")
    print(f"{a:10s}" + "".join(f"{c:>14s}" for c in cells))

VERBS = ["go", "take", "open", "close", "examine", "look", "inventory", "use", "clean", "heat", "cool"]
print("\nactions per game on those games:")
print(" " * 10 + "".join(f"{v:>10s}" for v in VERBS + ["other"]))
for n, r in runs.items():
    c = collections.Counter()
    for k in both:
        for s in r[k]["trajectory"]:
            v = (s["action"] or "none").split()[0]
            c[v if v in VERBS else "other"] += 1
    print(f"{n:10s}" + "".join(f"{c[v] / len(both):10.2f}" for v in VERBS + ["other"]))
