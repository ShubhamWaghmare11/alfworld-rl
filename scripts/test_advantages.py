"""
python scripts/test_advantages.py

one game played twice. rollout A wins in 3 steps, rollout B wanders and loses.
both start in the same room (s0) and both visit the drawer (s1), then they split.

  A:  s0 -> s1 -> s2 -> win        rewards 0, 0, 10
  B:  s0 -> s1 -> s3 -> s4 (lost)  rewards 0, 0, 0, 0
"""
import math
import sys

sys.path.insert(0, ".")
from src.advantages import compute

st = lambda o: {"obs": o, "invalid": False}
A = {"group": "g", "won": True, "steps": [st("s0"), st("s1"), st("s2")]}
B = {"group": "g", "won": False, "steps": [st("s0"), st("s1"), st("s3"), st("s4")]}
stats = compute([A, B], gamma=0.95, step_weight=1.0, use_std=True)

# episode level: returns 10 and 0. mean 5, sample std 7.071 -> +0.707 / -0.707 on every step
e = 5 / math.sqrt(50)
# discounted returns of A: 0.95^2*10 = 9.025, 0.95*10 = 9.5, 10.  B: all 0
assert [round(s["ret"], 3) for s in A["steps"]] == [9.025, 9.5, 10.0]
# s0 and s1 are shared anchors: {9.025, 0} and {9.5, 0} -> +0.707 for A, -0.707 for B
# s2, s3, s4 are seen once -> no step advantage
expect_A = [e + e, e + e, e]
expect_B = [-e - e, -e - e, -e, -e]
for got, want in zip([s["adv"] for s in A["steps"] + B["steps"]], expect_A + expect_B):
    assert abs(got - want) < 1e-4, (got, want)
print("advantages ok:", [round(s["adv"], 3) for s in A["steps"]], [round(s["adv"], 3) for s in B["steps"]])
print("anchor stats:", stats)

# grpo = same thing without the step part
compute([A, B], step_weight=0.0)
assert all(abs(s["adv"] - e) < 1e-4 for s in A["steps"]) and all(abs(s["adv"] + e) < 1e-4 for s in B["steps"])

# an invalid action costs 0.1 and shows up as a lower return
C = {"group": "h", "won": True, "steps": [st("s0"), {"obs": "s1", "invalid": True}, st("s2")]}
D = {"group": "h", "won": True, "steps": [st("s0"), st("s1"), st("s2")]}
compute([C, D])
assert C["steps"][1]["adv"] < 0 < D["steps"][1]["adv"]
print("invalid penalty ok, grpo ok")
