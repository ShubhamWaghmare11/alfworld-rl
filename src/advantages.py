"""
GiGPO advantages (Feng et al. 2025), and GRPO as the special case step_weight=0.

an episode is a dict with
  group: id shared by the G rollouts of the same game
  won:   bool
  steps: list of dicts with "obs" (what the agent saw before acting) and "invalid" (bool)

episode advantage: compare each rollout's total return with the other rollouts of the same game
step advantage:    steps that started from the same observation inside a group form an anchor group,
                   compare their discounted returns. singleton anchor groups get 0.
final:             A = A_episode + step_weight * A_step, the same value for every token of that step
"""
import math
from collections import defaultdict


def _norm(values, use_std, eps=1e-6):
    n = len(values)
    if n < 2:
        return [0.0] * n
    mean = sum(values) / n
    if not use_std:
        return [v - mean for v in values]
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return [(v - mean) / (std + eps) for v in values]


def step_rewards(ep, success_reward=10.0, invalid_penalty=0.1):
    r = [-invalid_penalty if s["invalid"] else 0.0 for s in ep["steps"]]
    if r and ep["won"]:
        r[-1] += success_reward
    return r


def discounted(rewards, gamma):
    out, g = [0.0] * len(rewards), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def compute(episodes, gamma=0.95, step_weight=1.0, use_std=True, success_reward=10.0, invalid_penalty=0.1):
    """fills ep["steps"][t]["adv"] (and the pieces, for logging). returns anchor group stats."""
    groups = defaultdict(list)
    for ep in episodes:
        r = step_rewards(ep, success_reward, invalid_penalty)
        ep["return"] = sum(r)
        for s, g in zip(ep["steps"], discounted(r, gamma)):
            s["ret"] = g
        groups[ep["group"]].append(ep)

    sizes = []
    for eps in groups.values():
        for ep, a in zip(eps, _norm([ep["return"] for ep in eps], use_std)):
            for s in ep["steps"]:
                s["adv_ep"] = a

        anchors = defaultdict(list)
        for ep in eps:
            for s in ep["steps"]:
                anchors[s["obs"]].append(s)
        for steps in anchors.values():
            sizes.append(len(steps))
            for s, a in zip(steps, _norm([s["ret"] for s in steps], use_std)):
                s["adv_step"] = a

    for ep in episodes:
        for s in ep["steps"]:
            s["adv"] = s["adv_ep"] + step_weight * s["adv_step"]

    n = sum(sizes)
    return {"anchor_groups": len(sizes), "steps_in_shared_anchors": sum(k for k in sizes if k > 1) / max(1, n),
            "mean_anchor_size": n / max(1, len(sizes))}
