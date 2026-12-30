# python scripts/train_log.py LOG_FOLDER gigpo grpo gigpo_g1 ...
# share of steps with a nonzero advantage, success and episode length over training, from the training logs
import json
import os
import re
import sys

folder, names = sys.argv[1], sys.argv[2:]
BUCKETS = [(0, 30), (30, 60), (60, 90), (90, 120), (120, 150)]
logs = {}
for n in names:
    rows = {}
    for l in open(os.path.join(folder, n + ".log"), encoding="utf-8", errors="replace"):
        if l.startswith('{"iter"'):
            r = json.loads(l)
            rows[r["iter"]] = r  # a resumed run logs some iterations twice, keep the last
    logs[n] = rows

for key, title in [("frac_nonzero_adv", "share of steps with a nonzero advantage"), ("success", "training success"),
                   ("ep_len", "steps per training game"), ("kl_ref", "KL to the SFT model")]:
    print(f"\n{title}:")
    print(f"{'iterations':12s}" + "".join(f"{n:>10s}" for n in names))
    for a, b in BUCKETS:
        means = []
        for n in names:  # kl_ref is missing on iterations without an update
            v = [logs[n][i][key] for i in range(a, b) if key in logs[n][i]]
            means.append(sum(v) / len(v))
        print(f"{f'{a}-{b - 1}':12s}" + "".join(f"{m:10.3f}" for m in means))

print("\niterations where every training game was won: count, median steps with a nonzero advantage, iterations with none")
for n in names:
    s = sorted(r["samples"] for r in logs[n].values() if r["success"] == 1)
    print(f"  {n:10s} {len(s):3d} {s[len(s) // 2] if s else 0:6d} {sum(x == 0 for x in s):4d}")

print("\nlogged rollout + training time (the log-prob step and saving are not in these timers):")
for n in names:
    t = sum(r["t_rollout"] + r["t_train"] for r in logs[n].values())
    print(f"  {n:10s} {t / 3600:.2f} h, {t / len(logs[n]):.0f} s per iteration")

print("\nfirst and last timestamp in the log (month-day, no timestamps from the last iterations in some logs):")
for n in names:
    text = open(os.path.join(folder, n + ".log"), encoding="utf-8", errors="replace").read()
    t = re.findall(r"\d\d-\d\d \d\d:\d\d:\d\d", text)
    print(f"  {n:10s} {t[0]}  {t[-1]}")

print("\nfirst iterations (does the seed change anything?): success, steps, anchor groups, samples, iterations 0 to 3")
for n in names:
    print(f"  {n:10s} " + " | ".join("{success:.4f} {ep_len:.4f} {anchor_groups} {samples}".format(**logs[n][i]) for i in range(4)))
print("\nvllm seed warning in the logs:")
for n in names:
    text = open(os.path.join(folder, n + ".log"), encoding="utf-8", errors="replace").read()
    print(f"  {n:10s}", re.search(r"The global random seed is set to \d+", text).group())

print("\nnonzero-advantage share over iterations 120-125 only (the README's 120+ row was made when GRPO had 126 iterations):")
for n in names:
    print(f"  {n:10s} {sum(logs[n][i]['frac_nonzero_adv'] for i in range(120, 126)) / 6:.3f}")
