# python scripts/heat_games.py [run ...]
# heat games only: did the model pick up the goal object, carry it to the microwave, use the heat action
import glob
import json
import re
import sys

names = sys.argv[1:] or ["sft_r0_k10_0shot", "sft_noheat_0shot"]

for n in names:
    games = json.load(open(glob.glob(f"results/**/{n}.json", recursive=True)[0]))["results"]
    rows = []
    for g in games:
        if g["type"] != "pick_heat_then_place":
            continue
        obj = re.search(r"pick_heat_then_place_in_recep-(\w+?)-", g["gamefile"]).group(1).lower()
        steps = [(s["action"] or "", s["step"]) for s in g["trajectory"] if s["status"] in ("ok", "loose")]
        holding, r = False, {"took": 0, "at_microwave": 0, "put_in_microwave": 0, "heated": 0, "first_heat": 0}
        for a, step in steps:
            if a.startswith(f"take {obj} "):
                holding, r["took"] = True, 1
            elif a.startswith(f"move {obj} "):
                holding = False
                r["put_in_microwave"] |= "to microwave" in a
            elif a.startswith("go to microwave") and holding:
                r["at_microwave"] = 1
            elif a.startswith(f"heat {obj} "):
                r["heated"] = 1
                r["first_heat"] = r["first_heat"] or step
        rows.append((g, r))
    for label, keep in [("won", True), ("lost", False)]:
        rs = [r for g, r in rows if g["won"] == keep]
        if rs:
            print(f"{n:20s} {label:4s} {len(rs):2d} games: " + ", ".join(
                f"{k} {sum(r[k] for r in rs)}" for k in ["took", "at_microwave", "put_in_microwave", "heated"]))
    for g, r in rows:
        if not g["won"]:
            print(f"   LOST {g['task'][:45]:45s} " + " ".join(f"{k}={r[k]}" for k in ["took", "at_microwave", "put_in_microwave", "heated"]))
