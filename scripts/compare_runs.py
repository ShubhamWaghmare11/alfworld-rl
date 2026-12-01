"""Print a comparison table of every saved run.  Usage: python scripts/compare_runs.py [results/baselines]"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.metrics import summarize  # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else "results/baselines"
rows = []
for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
    run = json.load(open(path))
    s = summarize(run["results"])
    rows.append((run["run_name"], s))

print(f"{'run':30s} {'success':>8s} {'invalid':>8s} {'repeat':>8s} {'loops/game':>11s} {'steps':>6s}")
for name, s in rows:
    print(f"{name:30s} {s['success']:8.1%} {s['invalid_rate']:8.1%} {s['repeat_rate']:8.1%} "
          f"{s['location_loops_per_game']:11.1f} {s['avg_steps']:6.1f}")
