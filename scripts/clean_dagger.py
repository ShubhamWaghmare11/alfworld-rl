"""
python scripts/clean_dagger.py data/dagger_r1.jsonl data/dagger_r1_clean.jsonl

keeps a dagger label only where it is useful:
- the model disagreed with the expert (states it already handles add nothing but weight)
- the state is not a repeat of one seen earlier in the same game (loops otherwise flood the data)
dropped states keep their place in the history, their label is just removed.
"""
import collections
import json
import sys

inp, out = sys.argv[1], sys.argv[2]
stats = collections.Counter()
with open(inp) as f, open(out, "w") as w:
    for line in f:
        g = json.loads(line)
        seen = set()
        for s in g["steps"]:
            lab = s["expert"]
            if lab is None:
                stats["no_label"] += 1
                continue
            key = (s["obs"], lab)
            if s["action"] == lab:
                stats["agreed"] += 1
                s["expert"] = None
            elif key in seen:
                stats["repeat"] += 1
                s["expert"] = None
            else:
                stats["kept"] += 1
            seen.add(key)
        w.write(json.dumps(g) + "\n")
print(dict(stats))
