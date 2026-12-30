"""
python -m src.gigpo --model checkpoints/sft_r0_k10/epoch2 --out checkpoints/gigpo --run_name gigpo --wandb
python -m src.gigpo ... --step_weight 0 --run_name grpo          # GRPO: same run without the step advantage
python -m src.gigpo --model <tiny model> --rollout hf --device cpu --games 2 --group 2 --iters 2   # cpu smoke test

one iteration:
  1. pick N train games, play each G times (vllm, temperature 1)
  2. advantages per step (src/advantages.py)
  3. log-probs of the sampled tokens under the current model (old) and the frozen start model (ref)
  4. a few clipped policy-gradient updates with a KL penalty to ref
  5. copy the new weights into vllm
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # vllm in this process, so its weights can be swapped

import torch

from . import advantages
from .env import load_config, patch_textworld, task_type
from .parsing import parse_action
from .prompts import make_messages

PREFILL = "<think>"


# ---------------------------------------------------------------- env

def make_train_env(batch_size, max_steps):
    patch_textworld()
    from alfworld.agents.environment import get_environment
    config = load_config()
    config["general"]["training_method"] = "dqn"  # no expert wrapper, we don't need its labels here
    config["rl"]["training"]["max_nb_steps_per_episode"] = max_steps
    tw = get_environment("AlfredTWEnv")(config, train_eval="train")
    return tw.init_env(batch_size=batch_size), list(tw.game_files)


# ---------------------------------------------------------------- generation

class VllmRollout:
    def __init__(self, model_path, gpu_mem, max_new_tokens, temperature, seed=0, max_model_len=4096):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=gpu_mem,
                       max_model_len=max_model_len, enable_prefix_caching=True, seed=seed)
        self.sp = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, logprobs=0,
                                 stop=["</action>"], include_stop_str_in_output=True)

    def generate(self, prompt_ids):
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompt_ids], self.sp, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            lp = [d[t].logprob for t, d in zip(c.token_ids, c.logprobs)] if c.logprobs else None
            res.append((list(c.token_ids), lp))
        return res

    def load(self, model):
        weights = [(k, v.detach().to(torch.bfloat16)) for k, v in model.state_dict().items()]

        def _load(worker, w):
            getattr(worker, "worker", worker).model_runner.model.load_weights(w)

        self.llm.collective_rpc(_load, args=(weights,))
        self.llm.reset_prefix_cache()


class HfRollout:
    # slow, only for cpu tests or if the vllm weight swap breaks
    def __init__(self, model, tok, max_new_tokens, temperature, device):
        self.model, self.tok, self.n, self.t, self.device = model, tok, max_new_tokens, temperature, device

    @torch.no_grad()
    def generate(self, prompt_ids):
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        T = max(len(p) for p in prompt_ids)
        x = torch.full((len(prompt_ids), T), pad, dtype=torch.long)
        att = torch.zeros_like(x)
        for i, p in enumerate(prompt_ids):
            x[i, T - len(p):] = torch.tensor(p)
            att[i, T - len(p):] = 1
        self.model.eval()
        self.model.config.use_cache = True
        out = self.model.generate(input_ids=x.to(self.device), attention_mask=att.to(self.device), max_new_tokens=self.n,
                                  do_sample=self.t > 0, temperature=self.t if self.t > 0 else None, top_p=None, top_k=None,
                                  pad_token_id=pad, stop_strings=["</action>"], tokenizer=self.tok)
        self.model.config.use_cache = False
        self.model.train()
        res = []
        for row in out[:, T:].tolist():
            while row and row[-1] == pad:
                row.pop()
            res.append((row or [self.tok.eos_token_id], None))
        return res

    def load(self, model):
        pass


# ---------------------------------------------------------------- rollouts

def play(env, games, group, gen, tok, max_steps, k):
    order = [gf for gf in games for _ in range(group)]
    env._gamefiles_iterator = iter(order)  # textworld takes the next batch_size games from this iterator
    obs, info = env.reset()
    B = len(obs)
    eps = []
    for b in range(B):
        task = re.search(r"Your task is to: (.*)", obs[b]).group(1).strip()
        eps.append({"group": order[b], "gamefile": order[b], "type": task_type(order[b]), "task": task,
                    "obs": obs[b], "history": [], "steps": [], "won": False, "done": False})
    for t in range(max_steps):
        active = [b for b in range(B) if not eps[b]["done"]]
        if not active:
            break
        valid = {b: [c for c in info["admissible_commands"][b] if c != "help"] for b in active}
        prompts = []
        for b in active:
            msgs = make_messages(eps[b]["task"], eps[b]["history"], eps[b]["obs"], valid[b], t, max_steps, k)
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + PREFILL
            prompts.append(tok(text, add_special_tokens=False)["input_ids"])
        outs = gen.generate(prompts)
        actions = ["look"] * B
        for b, p, (resp, lp) in zip(active, prompts, outs):
            text = PREFILL + tok.decode(resp, skip_special_tokens=True)
            a, status = parse_action(text, valid[b])
            eps[b]["steps"].append({"obs": eps[b]["obs"], "prompt": p, "resp": resp, "vllm_lp": lp,
                                    "action": a, "status": status, "invalid": status not in ("ok", "loose")})
            actions[b] = a or "invalid action"
        obs, _, dones, info = env.step(actions)
        for b in active:
            e = eps[b]
            e["history"].append((e["steps"][-1]["action"] or "(no action)", obs[b]))
            e["obs"] = obs[b]
            e["won"] = bool(info["won"][b])
            if dones[b] or e["won"]:
                e["done"] = True
    return eps


# ---------------------------------------------------------------- log-probs

def micro_batches(samples, max_tokens):
    idx = sorted(range(len(samples)), key=lambda i: len(samples[i]["prompt"]) + len(samples[i]["resp"]))
    out, cur = [], []
    for i in idx:
        L = len(samples[i]["prompt"]) + len(samples[i]["resp"])
        if cur and (len(cur) + 1) * L > max_tokens:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def token_logps(model, samples, ids, pad_id, device):
    """log-prob of every response token, in order, for samples[ids]. returns one flat tensor."""
    seqs = [samples[i]["prompt"] + samples[i]["resp"] for i in ids]
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros_like(x)
    mask = torch.zeros((len(seqs), T), dtype=torch.bool)  # positions whose next token is a response token
    for r, (i, s) in enumerate(zip(ids, seqs)):
        x[r, :len(s)] = torch.tensor(s)
        att[r, :len(s)] = 1
        p, n = len(samples[i]["prompt"]), len(samples[i]["resp"])
        mask[r, p - 1: p - 1 + n] = True
    x, att, mask = x.to(device), att.to(device), mask.to(device)
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
        h = model.model(input_ids=x, attention_mask=att).last_hidden_state
        logits = model.lm_head(h[mask]).float()
    targets = x[:, 1:][mask[:, :-1]]  # mask never covers the last position, so this lines up with h[mask]
    return torch.log_softmax(logits, -1).gather(-1, targets[:, None]).squeeze(-1)


@torch.no_grad()
def fill_logps(model, samples, key, pad_id, device, max_tokens):
    was = model.training
    model.eval()
    for ids in micro_batches(samples, max_tokens):
        lp = token_logps(model, samples, ids, pad_id, device).cpu()
        o = 0
        for i in ids:
            n = len(samples[i]["resp"])
            samples[i][key] = lp[o:o + n]
            o += n
    model.train(was)


# ---------------------------------------------------------------- update

def update(model, opt, samples, args, pad_id, device):
    random.shuffle(samples)
    chunk = math.ceil(len(samples) / args.mini_batches)
    stats = {"pg_loss": 0.0, "kl_ref": 0.0, "clip_frac": 0.0, "grad_norm": 0.0, "tokens": 0}
    for m in range(0, len(samples), chunk):
        mb = samples[m: m + chunk]
        n_tok = sum(len(s["resp"]) for s in mb)
        for ids in micro_batches(mb, args.max_tokens):
            lp = token_logps(model, mb, ids, pad_id, device)
            old = torch.cat([mb[i]["old_lp"] for i in ids]).to(device)
            ref = torch.cat([mb[i]["ref_lp"] for i in ids]).to(device)
            adv = torch.cat([torch.full((len(mb[i]["resp"]),), mb[i]["adv"]) for i in ids]).to(device)
            ratio = torch.exp(lp - old)
            pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - args.clip, 1 + args.clip))
            d = ref - lp
            kl = torch.exp(d) - d - 1  # "low_var_kl", k3 estimator, always >= 0
            loss = (pg + args.kl_coef * kl).sum() / n_tok
            loss.backward()
            stats["pg_loss"] += pg.sum().item()
            stats["kl_ref"] += kl.sum().item()
            stats["clip_frac"] += ((ratio - 1).abs() > args.clip).sum().item()
            stats["tokens"] += lp.numel()
        stats["grad_norm"] += torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item() / args.mini_batches
        opt.step()
        opt.zero_grad(set_to_none=True)
    n = max(1, stats.pop("tokens"))
    return {"pg_loss": stats["pg_loss"] / n, "kl_ref": stats["kl_ref"] / n, "clip_frac": stats["clip_frac"] / n,
            "grad_norm": stats["grad_norm"]}


# ---------------------------------------------------------------- checkpoints

def save(model, tok, path, hub_repo=None):
    sd = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
    model.save_pretrained(path, state_dict=sd, safe_serialization=True)
    tok.save_pretrained(path)
    if hub_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        # public: private storage on the free HF plan fills up after a few runs of 3 GB checkpoints
        api.create_repo(hub_repo, private=False, exist_ok=True)
        api.upload_folder(folder_path=path, path_in_repo=os.path.basename(path), repo_id=hub_repo,
                          commit_message=os.path.basename(path))


def save_state(model, opt, it, path):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it,
                "rng": random.getstate()}, tmp)
    os.replace(tmp, path)


def check_sync(gen, model, ref, tok, device):
    # without this a failed weight swap is silent: training would continue on samples from the old model.
    # 1. same weights in both: the normal bf16 vllm vs pytorch gap
    # 2. nudge every weight by 1% of its spread, push to vllm: vllm should follow the nudged model,
    #    about as closely as in 1, and clearly not the original one
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tasks = ["put a mug in the fridge.", "find two pencil and put them in desk.",
             "heat some egg and put it in countertop.", "look at bowl under the desklamp."]
    prompts = [tok(tok.apply_chat_template([{"role": "user", "content": f"Your task is to: {t}"}], tokenize=False,
                                           add_generation_prompt=True) + PREFILL, add_special_tokens=False)["input_ids"]
               for t in tasks]

    def gap(m):
        outs = gen.generate(prompts)
        s = [{"prompt": p, "resp": r} for p, (r, _) in zip(prompts, outs)]
        fill_logps(m, s, "lp", pad, device, 8192)
        n = sum(len(x["resp"]) for x in s)
        return sum(abs(x["lp"].sum().item() - sum(lp)) for x, (_, lp) in zip(s, outs)) / n, outs, s

    base, _, _ = gap(model)
    with torch.no_grad():
        for prm in model.parameters():
            prm.add_(torch.randn_like(prm) * prm.std() * 0.01)
    gen.load(model)
    new, outs, s = gap(model)
    fill_logps(ref, s, "ref", pad, device, 8192)
    old = sum(abs(x["ref"].sum().item() - sum(lp)) for x, (_, lp) in zip(s, outs)) / sum(len(x["resp"]) for x in s)
    model.load_state_dict({k: v.to(torch.float32) for k, v in ref.state_dict().items()})
    gen.load(model)
    print(f"sync check (per-token log-prob gap): same weights {base:.4f} | nudged model {new:.4f} | "
          f"original model {old:.4f}", flush=True)
    assert new < old / 2 and new < 3 * base + 0.05, "vllm did not pick up the new weights"


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="checkpoints/gigpo")
    p.add_argument("--hf_repo", default="")
    p.add_argument("--run_name", default="gigpo")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--games", type=int, default=16, help="different games per iteration")
    p.add_argument("--group", type=int, default=8, help="rollouts per game")
    p.add_argument("--step_weight", type=float, default=1.0, help="0 = GRPO")
    p.add_argument("--no_std", action="store_true", help="mean_norm instead of mean_std_norm")
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--kl_coef", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--mini_batches", type=int, default=4)
    p.add_argument("--max_tokens", type=int, default=16384)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--history_k", type=int, default=10)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--rollout", default="vllm", choices=["vllm", "hf"])
    p.add_argument("--gpu_mem", type=float, default=0.3)
    p.add_argument("--save_every", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--check_sync", action="store_true")
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = args.device
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    gen = None
    if args.rollout == "vllm":  # first, so vllm takes its memory share before the training model
        gen = VllmRollout(args.model, args.gpu_mem, args.max_new_tokens, args.temperature, args.seed)
    # after vllm: it sets the global seed to 0 when it starts, which overwrote ours in the runs up to Dec 30
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    ref = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    ref.to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01,
                            fused=device == "cuda")
    if gen is None:
        gen = HfRollout(model, tok, args.max_new_tokens, args.temperature, device)

    if args.check_sync and args.rollout == "vllm":
        check_sync(gen, model, ref, tok, device)

    os.makedirs(args.out, exist_ok=True)
    state_path = os.path.join(args.out, "state.pt")
    start = 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        random.setstate(st["rng"])
        start = st["iter"] + 1
        gen.load(model)
        print(f"resumed at iter {start}")

    env, train_games = make_train_env(args.games * args.group, args.max_steps)
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="alfworld-rl", name=args.run_name, job_type="rl", config=vars(args), resume="allow",
                         id=args.run_name)

    for it in range(start, args.iters):
        t0 = time.time()
        games = random.sample(train_games, args.games)
        eps = play(env, games, args.group, gen, tok, args.max_steps, args.history_k)
        t_roll = time.time() - t0

        anchor = advantages.compute(eps, args.gamma, args.step_weight, not args.no_std)
        samples = [s for e in eps for s in e["steps"] if abs(s["adv"]) > 1e-6 and s["resp"]]
        fill_logps(model, samples, "old_lp", pad_id, device, args.max_tokens)
        fill_logps(ref, samples, "ref_lp", pad_id, device, args.max_tokens)
        gaps = [abs(s["old_lp"].sum().item() - sum(s["vllm_lp"])) / len(s["resp"]) for s in samples
                if s["vllm_lp"] and len(s["vllm_lp"]) == len(s["resp"])]
        t1 = time.time()
        upd = update(model, opt, samples, args, pad_id, device) if samples else {}
        gen.load(model)
        t_train = time.time() - t1

        steps = [s for e in eps for s in e["steps"]]
        by_type = {}
        for e in eps:
            by_type.setdefault(e["type"], []).append(e["won"])
        log = {"iter": it, "success": sum(e["won"] for e in eps) / len(eps),
               "return": sum(e["return"] for e in eps) / len(eps),
               "ep_len": len(steps) / len(eps), "invalid_rate": sum(s["invalid"] for s in steps) / max(1, len(steps)),
               "samples": len(samples), "frac_nonzero_adv": len(samples) / max(1, len(steps)),
               "logp_gap": sum(gaps) / len(gaps) if gaps else 0.0,
               "t_rollout": t_roll, "t_train": t_train, **anchor, **upd}
        log.update({f"success/{k}": sum(v) / len(v) for k, v in by_type.items()})
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in log.items()}), flush=True)
        if run:
            run.log(log, step=it)

        if (it + 1) % args.save_every == 0 or it + 1 == args.iters:
            path = os.path.join(args.out, f"iter_{it + 1:04d}")
            save(model, tok, path, args.hf_repo or None)
            save_state(model, opt, it, state_path)
            if args.hf_repo and it + 1 != args.iters:
                shutil.rmtree(path)
            print("saved", path, flush=True)

    if run:
        run.finish()


if __name__ == "__main__":
    main()
