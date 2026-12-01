"""Replay one game from a results file.  Usage: python scripts/show_game.py results/baselines/RUN.json [game_index]"""
import json
import sys

run = json.load(open(sys.argv[1]))
results = run["results"]
i = int(sys.argv[2]) if len(sys.argv) > 2 else next((j for j, g in enumerate(results) if g["won"]), 0)
g = results[i]
print(f"TASK: {g['task']} ({g['type']}) | won={g['won']} | steps={g['steps']}\n" + "-" * 60)
for s in g["trajectory"]:
    mark = {"ok": "✓", "loose": "~", "not_in_list": "✗", "no_tag": "?"}[s["status"]]
    print(f"{s['step']:3d} {mark} {str(s['action'])[:34]:34s} → {' '.join(s['obs'].split())[:70]}")
