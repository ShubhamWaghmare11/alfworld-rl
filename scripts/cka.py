# python scripts/cka.py
# linear CKA between models, layer by layer, on the same 2,551 game states
# 1.0 = same representation (up to rotation and scale), lower = more change
import numpy as np

LAYERS = [0, 4, 8, 12, 16, 20, 24, 28]
names = ["base", "sft", "grpo", "gigpo"]
acts = {n: np.load(f"results/probe/acts_{n}.npy") for n in names}  # [states, layers, hidden]


def cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    xy = np.linalg.norm(y.T @ x) ** 2
    return xy / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y))


pairs = [("base", "sft"), ("sft", "grpo"), ("sft", "gigpo"), ("grpo", "gigpo"), ("base", "gigpo")]
print(f"{'layer':>5s} " + " ".join(f"{a + '-' + b:>12s}" for a, b in pairs))
for li, layer in enumerate(LAYERS):
    if layer == 0:
        continue  # layer 0 is the embedding of the last token, always "<think>", so it's the same for every state
    row = [cka(acts[a][:, li].astype(np.float64), acts[b][:, li].astype(np.float64)) for a, b in pairs]
    print(f"{layer:5d} " + " ".join(f"{v:12.3f}" for v in row))
