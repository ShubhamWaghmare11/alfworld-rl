# python scripts/obs_breakdown.py
# observation log-prob per model, split by what happened before the observation
import json

import numpy as np

names = ["base", "sft", "grpo", "gigpo"]
WINDOW = 10
states = [json.loads(line) for line in open("results/probe/states.jsonl")]
lp = {n: np.load(f"results/probe/obs_logp_{n}.npy") for n in names}

# label each observation by the action that produced it
labels, visits = [], {}
for i, s in enumerate(states):
    a, step = s["last_action"], s["step"]
    if s["step"] == 0 or a is None:
        labels.append(None)
        continue
    if a.startswith("go to "):
        key = (s["game"], a)
        prev = visits.get(key)
        if prev is None:
            labels.append("go to: new place")
        elif step - prev <= WINDOW:
            labels.append("go to: revisit, in window")
        else:
            labels.append("go to: revisit, out of window")
        visits[key] = step
    else:
        labels.append(a.split(" ")[0])  # open, take, move, close, heat, ...

groups = {}
for i, lab in enumerate(labels):
    if lab is not None and not np.isnan(lp["base"][i]):
        groups.setdefault(lab, []).append(i)

print(f"{'observation after':32s} {'n':>5s} " + " ".join(f"{n:>7s}" for n in names) + "   sft-base  gigpo-sft")
for lab, idx in sorted(groups.items(), key=lambda x: -len(x[1])):
    if len(idx) < 20:
        continue
    idx = np.array(idx)
    means = [lp[n][idx].mean() for n in names]
    d1 = lp["sft"][idx] - lp["base"][idx]
    d2 = lp["gigpo"][idx] - lp["sft"][idx]
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    print(f"{lab:32s} {len(idx):5d} " + " ".join(f"{m:7.2f}" for m in means)
          + f"   {d1.mean():+.2f}±{se(d1):.2f}  {d2.mean():+.2f}±{se(d2):.2f}")
