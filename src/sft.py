"""
python -m src.sft --data data/sft_r0.jsonl --check
python -m src.sft --data data/sft_r0.jsonl --out checkpoints/sft_r0 --hf_repo USER/alfworld-qwen1.5b-sft-r0 --wandb
"""
import argparse
import json
import math
import os
import random
import shutil
import time

import torch
import torch.nn.functional as F

IGNORE = -100
PREFILL = "<think>"


def encode(tok, row):
    # prompt is tokenized on its own, exactly like vllm does at eval time (prompt + prefilled <think>)
    prompt = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True) + PREFILL
    assert row["target"].startswith(PREFILL)
    answer = row["target"][len(PREFILL):] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    act_at = answer.index("<action>")
    return {"input_ids": p_ids + a["input_ids"],
            "labels": [IGNORE] * len(p_ids) + a["input_ids"],
            "is_action": [False] * len(p_ids) + [e > act_at for _, e in a["offset_mapping"]]}


def load_split(path, tok, split, max_len):
    rows = [json.loads(line) for line in open(path)]
    rows = [r for r in rows if r["split"] == split]
    out = [encode(tok, r) for r in rows]
    kept = [x for x in out if len(x["input_ids"]) <= max_len]
    if len(kept) < len(out):
        print(f"{split}: dropped {len(out) - len(kept)} examples longer than {max_len}")
    return kept


def check_masking(path, tok, n=200):
    rows = [json.loads(line) for line in open(path)][:n]
    for r in rows:
        ex = encode(tok, r)
        learned = tok.decode([t for t, y in zip(ex["input_ids"], ex["labels"]) if y != IGNORE])
        action = tok.decode([t for t, a in zip(ex["input_ids"], ex["is_action"]) if a])
        assert learned == r["target"][len(PREFILL):] + tok.eos_token, (learned, r["target"])
        assert action.endswith("</action>" + tok.eos_token) and "<action>" in action, action
        assert sum(y != IGNORE for y in ex["labels"]) < len(ex["labels"])
    ex = encode(tok, rows[0])
    full = tok.decode(ex["input_ids"])
    cut = next(i for i, y in enumerate(ex["labels"]) if y != IGNORE)
    print(full[-700:].replace(tok.decode(ex["input_ids"][cut:]), "[[" + tok.decode(ex["input_ids"][cut:]) + "]]"))
    print(f"\nmasking ok on {len(rows)} rows. [[...]] is the only part with loss")


def make_batches(examples, max_tokens, seed):
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    batches = []
    for c in range(0, len(idx), 1024):
        chunk = sorted(idx[c: c + 1024], key=lambda i: len(examples[i]["input_ids"]))
        cur = []
        for i in chunk:
            if cur and (len(cur) + 1) * len(examples[i]["input_ids"]) > max_tokens:
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(examples, ids, pad_id, device):
    T = max(len(examples[i]["input_ids"]) for i in ids)
    x = torch.full((len(ids), T), pad_id, dtype=torch.long)
    y = torch.full((len(ids), T), IGNORE, dtype=torch.long)
    act = torch.zeros((len(ids), T), dtype=torch.bool)
    att = torch.zeros((len(ids), T), dtype=torch.long)
    for b, i in enumerate(ids):
        e = examples[i]
        n = len(e["input_ids"])
        x[b, :n] = torch.tensor(e["input_ids"])
        y[b, :n] = torch.tensor(e["labels"])
        act[b, :n] = torch.tensor(e["is_action"])
        att[b, :n] = 1
    return x.to(device), y.to(device), act.to(device), att.to(device)


def token_losses(model, x, y, att):
    # only run lm_head on positions that have a label, full logits for 16k tokens x 152k vocab don't fit
    h = model.model(input_ids=x, attention_mask=att).last_hidden_state[:, :-1]
    y = y[:, 1:]
    mask = y != IGNORE
    logits = model.lm_head(h[mask]).float()
    return F.cross_entropy(logits, y[mask], reduction="none"), logits.argmax(-1) == y[mask], mask


@torch.no_grad()
def evaluate(model, examples, max_tokens, pad_id, device):
    model.eval()
    tot = {"loss": 0.0, "n": 0, "act_loss": 0.0, "act_n": 0, "rows": 0, "exact": 0}
    for ids in make_batches(examples, max_tokens, seed=0):
        x, y, act, att = collate(examples, ids, pad_id, device)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            loss, correct, mask = token_losses(model, x, y, att)
        is_act = act[:, 1:][mask]
        row = mask.nonzero()[:, 0]
        wrong = torch.zeros(len(ids), device=device).index_add_(0, row[is_act], (~correct[is_act]).float())
        tot["loss"] += loss.sum().item()
        tot["n"] += loss.numel()
        tot["act_loss"] += loss[is_act].sum().item()
        tot["act_n"] += is_act.sum().item()
        tot["rows"] += len(ids)
        tot["exact"] += (wrong == 0).sum().item()
    model.train()
    return {"val_loss": tot["loss"] / tot["n"], "val_action_loss": tot["act_loss"] / tot["act_n"],
            "val_action_exact": tot["exact"] / tot["rows"]}


def lr_at(step, total, peak, warmup, floor=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def save(model, tok, path, hub_repo=None, msg=""):
    # weights only, in bf16. each checkpoint goes to its own folder on the hub (load with subfolder="step_0100")
    sd = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
    model.save_pretrained(path, state_dict=sd, safe_serialization=True)
    tok.save_pretrained(path)
    if hub_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(hub_repo, private=True, exist_ok=True)
        name = os.path.basename(path)
        api.upload_folder(folder_path=path, path_in_repo=name, repo_id=hub_repo, commit_message=msg or name)


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out", default="checkpoints/sft")
    p.add_argument("--hf_repo", default="")
    p.add_argument("--run_name", default="")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--max_tokens", type=int, default=16384)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true")
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--wandb", action="store_true")
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.check:
        check_masking(args.data, tok)
        return

    assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8, "needs a bf16 gpu (A100/L4/L40S/...)"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    train = load_split(args.data, tok, "train", args.max_len)
    val = load_split(args.data, tok, "val", args.max_len)
    print(f"train {len(train)}  val {len(val)}")

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    per_epoch = math.ceil(len(make_batches(train, args.max_tokens, 0)) / args.accum)
    total = args.max_steps or per_epoch * args.epochs
    print(f"{per_epoch} steps per epoch, {total} total")

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="alfworld-rl", name=args.run_name or os.path.basename(args.out), job_type="sft",
                         config={**vars(args), "n_train": len(train), "n_val": len(val), "steps": total})

    log = lambda d, s: run.log(d, step=s) if run else None
    first = evaluate(model, val, args.max_tokens, pad_id, device)
    print("before training:", {k: round(v, 4) for k, v in first.items()})
    log(first, 0)

    step, t0, seen_tok = 0, time.time(), 0
    for epoch in range(args.epochs):
        batches = make_batches(train, args.max_tokens, seed=args.seed + epoch)
        for g in range(0, len(batches), args.accum):
            group = batches[g: g + args.accum]
            cols = [collate(train, ids, pad_id, device) for ids in group]
            n_lab = sum((y[:, 1:] != IGNORE).sum().item() for _, y, _, _ in cols)
            loss_sum = 0.0
            for x, y, _, att in cols:
                with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                    loss, _, _ = token_losses(model, x, y, att)
                (loss.sum() / n_lab).backward()
                loss_sum += loss.sum().item()
                seen_tok += att.sum().item()
            lr = lr_at(step, total, args.lr, args.warmup)
            for pg in opt.param_groups:
                pg["lr"] = lr
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % 10 == 0 or step == 1:
                el = time.time() - t0
                d = {"loss": loss_sum / n_lab, "lr": lr, "grad_norm": gn, "epoch": epoch + g / len(batches),
                     "tok_per_s": seen_tok / el, "gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
                print(f"step {step}/{total} | loss {d['loss']:.4f} | gn {gn:.2f} | lr {lr:.2e} | "
                      f"{d['tok_per_s']:.0f} tok/s | {d['gpu_gb']:.1f} GB | {el / 60:.1f} min")
                log(d, step)
            if step % args.eval_every == 0:
                ev = evaluate(model, val, args.max_tokens, pad_id, device)
                print("  val:", {k: round(v, 4) for k, v in ev.items()})
                log(ev, step)
            if args.save_every and step % args.save_every == 0 and step < total:
                path = os.path.join(args.out, f"step_{step:04d}")
                save(model, tok, path, args.hf_repo or None, f"step {step}")
                if args.hf_repo:
                    shutil.rmtree(path)
                print("saved", path)
            if step >= total:
                break

        ev = evaluate(model, val, args.max_tokens, pad_id, device)
        print(f"epoch {epoch + 1} val:", {k: round(v, 4) for k, v in ev.items()})
        log(ev, step)
        path = os.path.join(args.out, f"epoch{epoch + 1}")
        save(model, tok, path, args.hf_repo or None, f"epoch {epoch + 1}, val_loss {ev['val_loss']:.4f}")
        print("saved", path)
        if step >= total:
            break

    if run:
        run.summary.update(ev)
        run.finish()


if __name__ == "__main__":
    main()
