"""Summary metrics for a list of game results (as saved by src.eval)."""
from collections import defaultdict


def location_loops(game):
    """Invalid 'go to X' while already standing at X (the main baseline failure)."""
    loc, n = None, 0
    for s in game["trajectory"]:
        a = s["action"] or ""
        if a.startswith("go to "):
            if s["status"] in ("ok", "loose"):
                loc = a[6:]
            elif loc == a[6:]:
                n += 1
    return n


def summarize(results):
    steps = sum(g["steps"] for g in results)
    statuses = defaultdict(int)
    repeats = 0
    for g in results:
        tr = g["trajectory"]
        for s in tr:
            statuses[s["status"]] += 1
        repeats += sum(a["action"] == b["action"] for a, b in zip(tr, tr[1:]))
    by_type = defaultdict(lambda: [0, 0])
    for g in results:
        by_type[g["type"]][0] += 1
        by_type[g["type"]][1] += g["won"]
    out = {
        "games": len(results),
        "success": sum(g["won"] for g in results) / len(results),
        "avg_steps": steps / len(results),
        "invalid_rate": (statuses["not_in_list"] + statuses["no_tag"]) / steps,
        "loose_rate": statuses["loose"] / steps,
        "repeat_rate": repeats / steps,
        "location_loops_per_game": sum(location_loops(g) for g in results) / len(results),
    }
    for t, (n, w) in sorted(by_type.items()):
        out[f"success/{t}"] = w / n
    return out


def print_summary(s, title=""):
    if title:
        print(title)
    print(f"Success rate:        {s['success']:.1%}  ({round(s['success'] * s['games'])}/{s['games']})")
    print(f"Avg steps per game:  {s['avg_steps']:.1f}")
    print(f"Invalid-action rate: {s['invalid_rate']:.1%}")
    print(f"Loose-format rate:   {s['loose_rate']:.1%}")
    print(f"Repeat rate:         {s['repeat_rate']:.1%}")
    print(f"Location loops/game: {s['location_loops_per_game']:.1f}")
    for k, v in s.items():
        if k.startswith("success/"):
            print(f"  {k[8:]:24s} {v:.1%}")
