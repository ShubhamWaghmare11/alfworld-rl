# python scripts/by_type.py [run ...]
# success and average steps per task type, same games for every run
import glob
import json
import sys

names = sys.argv[1:] or ["sft_r0_k10_0shot", "sft_noheat_0shot"]
runs = {}
for n in names:
    games = json.load(open(glob.glob(f"results/**/{n}.json", recursive=True)[0]))["results"]
    runs[n] = {g["gamefile"].split("valid_unseen/")[-1]: g for g in games}
keys = sorted(runs[names[0]])
assert all(sorted(r) == keys for r in runs.values()), "runs have different games"

print(f"{'task type':24s} {'games':>5s} " + " ".join(f"{n:>22s}" for n in names))
types = sorted({g["type"] for g in runs[names[0]].values()})
for t in types + ["all"]:
    ks = [k for k in keys if t in ("all", runs[names[0]][k]["type"])]
    cells = []
    for n in names:
        won = sum(runs[n][k]["won"] for k in ks)
        steps = sum(runs[n][k]["steps"] for k in ks) / len(ks)
        cells.append(f"{won:3d} {won / len(ks):6.1%} {steps:5.1f} st")
    print(f"{t:24s} {len(ks):5d} " + " ".join(f"{c:>22s}" for c in cells))
