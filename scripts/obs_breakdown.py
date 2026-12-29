# python scripts/obs_breakdown.py [name=folder ...]
# e.g. sftobs05=results/probe_obs adds a model probed later on the same replayed states
# observation log-prob per model, split by what happened before the observation
import json
import sys

import numpy as np

names = ["base", "sft", "grpo", "gigpo"]
WINDOW = 10
states = [json.loads(line) for line in open("results/probe/states.jsonl")]
lp = {n: np.load(f"results/probe/obs_logp_{n}.npy") for n in names}
extra = dict(a.split("=", 1) for a in sys.argv[1:])
for n, folder in extra.items():
    assert [json.loads(line) for line in open(f"{folder}/states.jsonl")] == states, f"{folder} has other states"
    lp[n] = np.load(f"{folder}/obs_logp_{n}.npy")
names += extra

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
        groups.setdefault("all", []).append(i)

print(f"{'observation after':32s} {'n':>5s} " + " ".join(f"{n:>8s}" for n in names) + "   sft-base  gigpo-sft"
      + "".join(f"  {n + '-sft':>12s}" for n in extra))
for lab, idx in sorted(groups.items(), key=lambda x: -len(x[1])):
    if len(idx) < 20:
        continue
    idx = np.array(idx)
    means = [lp[n][idx].mean() for n in names]
    d1 = lp["sft"][idx] - lp["base"][idx]
    d2 = lp["gigpo"][idx] - lp["sft"][idx]
    more = [lp[n][idx] - lp["sft"][idx] for n in extra]
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    print(f"{lab:32s} {len(idx):5d} " + " ".join(f"{m:8.2f}" for m in means)
          + f"   {d1.mean():+.2f}±{se(d1):.2f}  {d2.mean():+.2f}±{se(d2):.2f}"
          + "".join(f"  {f'{d.mean():+.2f}±{se(d):.2f}':>12s}" for d in more))
