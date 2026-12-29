import glob
import json
import sys

names = sys.argv[1:] or ["sft_r0_k10_0shot", "grpo_0shot", "gigpo_0shot"]
WINDOW = 10  # steps of history the model sees in its prompt

for n in names:
    games = json.load(open(glob.glob(f"results/**/{n}.json", recursive=True)[0]))["results"]
    for label, keep in [("lost", False), ("won", True)]:
        inside = outside = 0
        for g in games:
            if g["won"] != keep:
                continue
            last_visit = {}
            for s in g["trajectory"]:
                a = s["action"] or ""
                if a.startswith("go to ") and s["status"] in ("ok", "loose"):
                    place, step = a[6:], int(s["step"])
                    if place in last_visit:
                        if step - last_visit[place] <= WINDOW:
                            inside += 1
                        else:
                            outside += 1
                    last_visit[place] = step
        total = inside + outside
        if total:
            print(f"{n:20s} {label}: {total:4d} revisits, {inside / total:5.1%} to a place still in the window, "
                  f"{outside / total:5.1%} to one that had dropped out")