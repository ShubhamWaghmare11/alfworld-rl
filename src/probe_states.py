"""
Replays the games of one eval run, rebuilds the exact prompt the agent saw at every step, then runs
several models over those same prompts and saves, per model and per step:
  - how well the model predicts the current observation (mean log-prob of the observation tokens,
    given the task, the history and the last action), and
  - the hidden state at the last prompt token for a few layers (for CKA and probes).

python -m src.probe_states --replay sft_r0_k10_0shot --out /workspace/probe \
    --models base=Qwen/Qwen2.5-1.5B-Instruct sft=/workspace/checkpoints/sft_r0_k10/epoch2
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from .env import make_env, task_type
from .prompts import make_messages


def game_key(path):
    return path.split("valid_unseen/")[-1]


def replay(run_name, k, max_games, max_steps=50):
    path = glob.glob(f"results/**/{run_name}.json", recursive=True)[0]
    games = json.load(open(path))["results"][:max_games or None]
    files = {game_key(f): f for f in glob.glob(os.path.expandvars(
        "$ALFWORLD_DATA/json_2.1.1/valid_unseen/*/*/game.tw-pddl"))}
    env, _ = make_env("unseen", 1, max_episode_steps=max_steps)

    states, mismatches = [], 0
    for gi, g in enumerate(games):
        env._gamefiles_iterator = iter([files[game_key(g["gamefile"])]])
        obs, info = env.reset()
        obs = obs[0]
        task = re.search(r"Your task is to: (.*)", obs).group(1).strip()
        history = []
        for t, rec in enumerate(g["trajectory"]):
            valid = [c for c in info["admissible_commands"][0] if c != "help"]
            states.append({"game": gi, "key": game_key(g["gamefile"]), "type": task_type(g["gamefile"]),
                           "won": g["won"], "step": t, "obs": obs, "action": rec["action"],
                           "last_action": history[-1][0] if history else None,
                           "messages": make_messages(task, history, obs, valid, t, max_steps, k)})
            a = rec["action"]
            obs, _, dones, info = env.step([a or "invalid action"])
            obs = obs[0]
            mismatches += " ".join(obs.split()) != " ".join(rec["obs"].split())
            history.append((a or "(no action)", obs))
            if dones[0] or info["won"][0]:
                break
    print(f"replayed {len(games)} games, {len(states)} states, {mismatches} observations differ from the eval run")
    return states


def run_model(name, model_path, states, layers, out, device, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    lm = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=getattr(torch, dtype)).to(device).eval()

    acts = np.zeros((len(states), len(layers), lm.config.hidden_size), dtype=np.float16)
    obs_lp = np.full(len(states), np.nan, dtype=np.float32)
    obs_ntok = np.zeros(len(states), dtype=np.int32)

    for i, s in enumerate(states):
        prompt = tok.apply_chat_template(s["messages"], tokenize=False, add_generation_prompt=True) + "<think>"
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            o = lm(**enc.to(device), output_hidden_states=True)

        n = enc["input_ids"].shape[1]
        acts[i] = torch.stack([o.hidden_states[l][0, n - 1] for l in layers]).float().cpu().numpy()

        # the observation sits after "Current observation: " in the user message
        start = prompt.rfind("Current observation: ") + len("Current observation: ")
        end = start + len(s["obs"])
        # tokens overlapping the observation text (the first one may carry the space before it)
        pos = [j for j, (a, b) in enumerate(offsets) if b > start and a < end and b > a and j > 0]
        if s["step"] > 0 and pos:
            idx = torch.tensor(pos, device=device)
            logp = torch.log_softmax(o.logits[0, idx - 1].float(), -1)
            tgt = enc["input_ids"][0, idx]
            obs_lp[i] = logp.gather(-1, tgt[:, None]).mean().item()
            obs_ntok[i] = len(pos)
        if i % 200 == 0:
            print(f"{name}: {i}/{len(states)}", flush=True)

    np.save(os.path.join(out, f"acts_{name}.npy"), acts)
    np.save(os.path.join(out, f"obs_logp_{name}.npy"), obs_lp)
    np.save(os.path.join(out, f"obs_ntok_{name}.npy"), obs_ntok)
    print(f"{name}: mean observation log-prob {np.nanmean(obs_lp):.3f} over {np.sum(~np.isnan(obs_lp))} steps")
    del lm
    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--replay", default="sft_r0_k10_0shot", help="eval run whose games are replayed")
    p.add_argument("--models", nargs="+", required=True, help="name=path pairs")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--max_games", type=int, default=0)
    p.add_argument("--layers", default="0,4,8,12,16,20,24,28")
    p.add_argument("--out", default="probe")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    states = replay(args.replay, args.k, args.max_games)
    with open(os.path.join(args.out, "states.jsonl"), "w") as f:
        for s in states:
            f.write(json.dumps({k: v for k, v in s.items() if k != "messages"}) + "\n")

    layers = [int(x) for x in args.layers.split(",")]
    for pair in args.models:
        name, path = pair.split("=", 1)
        run_model(name, path, states, layers, args.out, args.device, args.dtype)


if __name__ == "__main__":
    main()
