# python scripts/probes_k50.py      (needs scikit-learn, reads results/probe_k50)
# with 50-step prompts, earlier visits up to 50 steps back are in the prompt.
# does the model still mark "I've been here" when the earlier visit is more than 10 steps back?
import json
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
LAYERS = [0, 4, 8, 12, 16, 20, 24, 28]
names = ["base", "sft", "grpo", "gigpo"]
states = [json.loads(line) for line in open("results/probe_k50/states.jsonl")]

# right after "go to X": new place, or revisit and how many steps since the last visit
idx, gap, visits = [], [], {}
for i, s in enumerate(states):
    a = s["last_action"]
    if s["step"] == 0 or not a or not a.startswith("go to "):
        continue
    prev = visits.get((s["game"], a))
    idx.append(i)
    gap.append(0 if prev is None else s["step"] - prev)
    visits[(s["game"], a)] = s["step"]
idx, gap = np.array(idx), np.array(gap)
games = np.array([s["game"] for s in states])[idx]
new, near, far = gap == 0, (gap > 0) & (gap <= 10), gap > 10
print(f"{new.sum()} new places, {near.sum()} revisits <=10 steps back, {far.sum()} revisits >10 steps back\n")


def cv_predict(x, y, groups):
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(x, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
        clf.fit(x[tr], y[tr])
        pred[te] = clf.predict(x[te])
    return pred


# one probe, new vs any revisit; then how many of each kind it catches
y = (gap > 0).astype(int)
print("share caught as revisit (new places: share correctly called new)")
print(f"{'':12s} " + " ".join(f"{'L' + str(l):>17s}" for l in LAYERS if l))
print(f"{'':12s} " + " ".join(f"{'new  near   far':>17s}" for l in LAYERS if l))
for n in names:
    acts = np.load(f"results/probe_k50/acts_{n}.npy", mmap_mode="r")
    cells = []
    for li, l in enumerate(LAYERS):
        if not l:
            continue
        p = cv_predict(acts[idx, li].astype(np.float32), y, games)
        cells.append(f"{(p[new] == 0).mean():.2f} {p[near].mean():5.2f} {p[far].mean():5.2f}")
    print(f"{n:12s} " + " ".join(f"{c:>17s}" for c in cells), flush=True)
