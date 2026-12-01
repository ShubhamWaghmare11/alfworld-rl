"""Evaluate a model on ALFWorld, many games in parallel.

Example:
    python -m src.eval --model Qwen/Qwen2.5-1.5B-Instruct --run_name qwen25_1p5b_0shot
    python -m src.eval --model Qwen/Qwen2.5-1.5B-Instruct --run_name qwen25_1p5b_2shot --n_shots 2
    python -m src.eval --backend random --run_name pipeline_test --max_steps 3   # no GPU needed
"""
import argparse
import json
import os
import re
import time

from .env import make_env, task_type
from .metrics import print_summary, summarize
from .parsing import parse_action
from .prompts import make_messages, render_examples


def run_eval(policy_batch, split="unseen", batch_size=16, max_steps=50, k=3, n_shots=0, log=print,
             checkpoint_path=None):
    """Plays every game of the split once. Returns a list of per-game results with full trajectories.
    If checkpoint_path is set, the results so far are written there after every finished batch."""
    env, n_games = make_env(split, batch_size)
    results, seen = [], set()
    while len(results) < n_games:
        obs, info = env.reset()
        B = len(obs)
        games = []
        for b in range(B):
            gf = info["extra.gamefile"][b]
            dup = gf in seen               # the env cycles; skip games we already played
            seen.add(gf)
            games.append({"gamefile": gf, "task": re.search(r"Your task is to: (.*)", obs[b]).group(1).strip(),
                          "type": task_type(gf), "obs": obs[b], "history": [], "trajectory": [],
                          "done": dup, "skip": dup, "won": False, "steps": 0,
                          "invalid": 0, "no_tag": 0, "loose": 0})
        for t in range(max_steps):
            active = [b for b in range(B) if not games[b]["done"]]
            if not active:
                break
            valids = {b: [c for c in info["admissible_commands"][b] if c != "help"] for b in active}
            msgs = [make_messages(games[b]["task"], games[b]["history"], games[b]["obs"], valids[b], t, max_steps, k,
                                  examples=render_examples(games[b]["type"], n_shots) if n_shots else "")
                    for b in active]
            texts = policy_batch(msgs)
            actions, parsed = ["look"] * B, {}
            for b, text in zip(active, texts):
                a, status = parse_action(text, valids[b])
                parsed[b] = (a, status, text)
                actions[b] = a or "invalid action"
            obs, _, dones, info = env.step(actions)
            for b in active:
                g = games[b]
                a, status, text = parsed[b]
                g["invalid"] += status not in ("ok", "loose")
                g["no_tag"] += status == "no_tag"
                g["loose"] += status == "loose"
                g["steps"] = t + 1
                g["obs"] = obs[b]
                g["history"].append((a or "(no action)", obs[b]))
                g["trajectory"].append({"step": t + 1, "output": text, "action": a, "status": status, "obs": obs[b]})
                g["won"] = bool(info["won"][b])
                if dones[b] or g["won"]:
                    g["done"] = True
        for g in games:
            if g["skip"] or len(results) >= n_games:
                continue
            results.append({key: g[key] for key in
                            ["gamefile", "task", "type", "won", "steps", "invalid", "no_tag", "loose", "trajectory"]})
            log(f"game {len(results):3d}/{n_games}: {g['type']:24s} won={str(g['won']):5s} "
                f"steps={g['steps']:2d} invalid={g['invalid']:2d}")
        if checkpoint_path:
            with open(checkpoint_path, "w") as f:
                json.dump(results, f)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--run_name", required=True)
    p.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers", "random"])
    p.add_argument("--split", default="unseen", choices=["unseen", "seen", "train"])
    p.add_argument("--n_shots", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--history_k", type=int, default=3)
    p.add_argument("--max_new_tokens", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    p.add_argument("--no_prefill_think", action="store_true", help="don't start replies with <think> (MiniCPM5)")
    p.add_argument("--template_kw", default="{}", help='JSON, e.g. \'{"enable_thinking": false}\' for MiniCPM5')
    p.add_argument("--repetition_penalty", type=float, default=1.0)
    p.add_argument("--out_dir", default="results/baselines")
    p.add_argument("--wandb", action="store_true", help="log the summary to Weights & Biases (project alfworld-rl)")
    args = p.parse_args()

    from .policy import load_policy
    policy_batch, backend = load_policy(args.model, args.backend, prefill_think=not args.no_prefill_think,
                                        template_kw=json.loads(args.template_kw),
                                        repetition_penalty=args.repetition_penalty,
                                        max_new_tokens=args.max_new_tokens, temperature=args.temperature)
    print("Backend:", backend)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.run_name}.json")
    t0 = time.time()
    results = run_eval(policy_batch, split=args.split, batch_size=args.batch_size, max_steps=args.max_steps,
                       k=args.history_k, n_shots=args.n_shots, checkpoint_path=out_path + ".partial")
    minutes = (time.time() - t0) / 60

    summary = summarize(results)
    run = {"run_name": args.run_name, "model": args.model, "backend": backend, "split": args.split,
           "settings": vars(args), "minutes": round(minutes, 1), "summary": summary, "results": results}
    with open(out_path, "w") as f:
        json.dump(run, f)
    if os.path.exists(out_path + ".partial"):
        os.remove(out_path + ".partial")
    print_summary(summary, f"\n{args.run_name} ({args.model}), {minutes:.1f} min")
    print("Saved", out_path)

    if args.wandb:
        import wandb
        wandb.init(project="alfworld-rl", name=args.run_name, job_type="eval", config=vars(args))
        wandb.log(summary)
        wandb.finish()


if __name__ == "__main__":
    main()
