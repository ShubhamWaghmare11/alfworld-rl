import glob
import json
import sys


def load(name):
    path = glob.glob(f"results/**/{name}.json", recursive=True)[0]
    games = json.load(open(path))["results"]
    # gamefile paths differ between machines, keep only the part after the split folder
    return {g["gamefile"].split("valid_unseen/")[-1]: g for g in games}


names = sys.argv[1:] or ["sft_r0_k10_0shot", "grpo_0shot", "gigpo_0shot"]
runs = {n: load(n) for n in names}
keys = sorted(runs[names[0]])

print("games failed by at least one run:\n")
print(f"{'game':60s} " + " ".join(f"{n[:12]:>12s}" for n in names))
for k in keys:
    row = [runs[n][k] for n in names]
    if all(g["won"] for g in row):
        continue
    cells = [("won " if g["won"] else "LOST") + f" {g['steps']:3d}" for g in row]
    print(f"{k.split('/')[0][:60]:60s} " + " ".join(f"{c:>12s}" for c in cells))

print("\nsteps on games every run won:")
both = [k for k in keys if all(runs[n][k]["won"] for n in names)]
for n in names:
    print(f"  {n:20s} {sum(runs[n][k]['steps'] for k in both) / len(both):.1f}  ({len(both)} games)")