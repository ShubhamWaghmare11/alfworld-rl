import glob
import json

CLOSED = ("drawer", "cabinet", "safe", "fridge", "microwave", "box")
names = ["sft_r0_k10_0shot", "grpo_0shot", "gigpo_0shot"]


def load(n):
    games = json.load(open(glob.glob(f"results/**/{n}.json", recursive=True)[0]))["results"]
    return {g["gamefile"].split("valid_unseen/")[-1]: g for g in games}


def found_in(game):
    # where the first object was picked up, e.g. "take watch 1 from drawer 5" -> drawer
    for s in game["trajectory"]:
        a = s["action"] or ""
        if a.startswith("take ") and s["status"] in ("ok", "loose"):
            return a.split(" from ")[-1].split(" ")[0]
    return None


runs = {n: load(n) for n in names}
groups = {"hidden": [], "visible": []}
for k in runs[names[0]]:
    # use the first run that won this game to decide where the object was
    winner = next((runs[n][k] for n in names if runs[n][k]["won"]), None)
    place = found_in(winner) if winner else None
    if place:
        groups["hidden" if place in CLOSED else "visible"].append(k)

for grp, keys in groups.items():
    print(f"\nobject {grp} ({len(keys)} games)")
    for n in names:
        won = sum(runs[n][k]["won"] for k in keys)
        steps = sum(runs[n][k]["steps"] for k in keys) / len(keys)
        print(f"  {n:20s} won {won}/{len(keys)}   avg steps {steps:.1f}")