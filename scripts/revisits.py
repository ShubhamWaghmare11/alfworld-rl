import glob
import json
import sys

names = sys.argv[1:] or ["sft_r0_k10_0shot", "grpo_0shot", "gigpo_0shot"]


def tour(game):
    # returns (revisits, step of the first revisit, number of distinct places)
    seen, revisits, first = set(), 0, None
    for s in game["trajectory"]:
        a = s["action"] or ""
        if a.startswith("go to ") and s["status"] in ("ok", "loose"):
            place = a[6:]
            if place in seen:
                revisits += 1
                first = first or int(s["step"])
            seen.add(place)
    return revisits, first, len(seen)


for n in names:
    games = json.load(open(glob.glob(f"results/**/{n}.json", recursive=True)[0]))["results"]
    won = [tour(g)[0] for g in games if g["won"]]
    print(f"\n{n}: won games revisit {sum(won) / len(won):.1f} times on average")
    for g in games:
        if not g["won"]:
            r, first, places = tour(g)
            name = g["gamefile"].split("valid_unseen/")[-1].split("/")[0]
            print(f"  LOST {name[:55]:55s} revisits {r:2d}  first at step {first}  distinct places {places}")