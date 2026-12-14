import glob
import json
import sys

CLOSED = ("drawer", "cabinet", "safe", "fridge", "microwave", "box")

names = sys.argv[1:] or ["sft_r0_k10_0shot", "grpo_0shot", "gigpo_0shot"]
print(f"{'run':20s} {'opens/game':>10s} {'go-to/game':>10s} {'go-to closed':>13s}")
for n in names:
    games = json.load(open(glob.glob(f"results/**/{n}.json", recursive=True)[0]))["results"]
    opens = gotos = gotos_closed = 0
    for g in games:
        for s in g["trajectory"]:
            a = s["action"] or ""
            if a.startswith("open "):
                opens += 1
            if a.startswith("go to "):
                gotos += 1
                if a[6:].split(" ")[0] in CLOSED:
                    gotos_closed += 1
    print(f"{n:20s} {opens / len(games):10.2f} {gotos / len(games):10.2f} {gotos_closed / gotos:12.1%}")