# python scripts/probes.py      (needs scikit-learn)
# linear probes on the saved hidden states, split by game, balanced accuracy (0.5 = chance for 2 classes)
#   revisit:   right after "go to X", is X a place visited earlier in the 10-step window, or a new place?
#   task type: control, 6 classes, should be easy for every model
import json
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
LAYERS = [0, 4, 8, 12, 16, 20, 24, 28]
WINDOW = 10
names = ["base", "sft", "grpo", "gigpo"]
states = [json.loads(line) for line in open("results/probe/states.jsonl")]

# revisit labels, same rule as obs_breakdown.py
rev_idx, rev_y, visits = [], [], {}
for i, s in enumerate(states):
    a = s["last_action"]
    if s["step"] == 0 or not a or not a.startswith("go to "):
        continue
    prev = visits.get((s["game"], a))
    if prev is None:
        rev_idx.append(i); rev_y.append(0)
    elif s["step"] - prev <= WINDOW:
        rev_idx.append(i); rev_y.append(1)
    visits[(s["game"], a)] = s["step"]
rev_idx, rev_y = np.array(rev_idx), np.array(rev_y)

types = sorted({s["type"] for s in states})
type_y = np.array([types.index(s["type"]) for s in states])
games = np.array([s["game"] for s in states])


def probe(x, y, groups):
    preds = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(x, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
        clf.fit(x[tr], y[tr])
        preds[te] = clf.predict(x[te])
    return balanced_accuracy_score(y, preds)


print(f"revisit probe: {len(rev_y)} states, {rev_y.sum()} revisits in window\n")
every3 = np.arange(0, len(states), 3)  # task type is an easy control, a third of the states is plenty
for task, idx, y in [("revisit", rev_idx, rev_y), ("task type", every3, type_y[every3])]:
    print(f"{task:10s} " + " ".join(f"{'L' + str(l):>6s}" for l in LAYERS if l))
    for n in names:
        acts = np.load(f"results/probe/acts_{n}.npy", mmap_mode="r")
        scores = [probe(acts[idx, li].astype(np.float32), y, games[idx]) for li, l in enumerate(LAYERS) if l]
        print(f"{n:10s} " + " ".join(f"{v:6.2f}" for v in scores), flush=True)
    print()
