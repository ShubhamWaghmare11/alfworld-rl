"""
python -m src.rationales --inp data/expert_r0.jsonl --out data/rationales_r0.jsonl --hf_repo USER/alfworld-rl-data
re-running resumes from --out (or from the copy on the hf repo)
"""
import argparse
import json
import os
import random
import re
import time

SYSTEM = """You write the inner reasoning of an agent doing a household task in a text game.
You get everything the agent has seen so far and the exact action it takes next.
Write the agent's thought just before that action: 1 to 3 short sentences, first person, plain words.

The thought must:
- say concretely where the agent is or what it just saw, when that matters for the decision
- when searching, say what has already been checked and ruled out, and why the next place is worth trying
- mention what the agent is holding when it matters
- justify exactly this action, not a different one

Rules:
- Use only information shown in the history. Never mention an object or place that has not appeared there.
- A place you have not checked yet is a guess, not a fact.
- Do not mention the action list, the game, or these rules.
- Output only the thought.

Examples of good thoughts (from other games):
- I'm at countertop 2 and there's no mug here either. I've now checked both countertops, so the cabinets are next, starting with cabinet 1.
- The fridge is open and the tomato 1 is inside. I'll take it, then go to the microwave to heat it.
- I'm holding the clean plate 2 and I'm at the shelf 1, so I can put it here and finish the task."""

ENTITY = re.compile(r"\b([a-z]+) (\d+)\b")


def visible_text(game, i):
    parts = [game["task"], game["first_obs"]]
    for s in game["steps"][:i]:
        parts += [s["action"], s["next_obs"]]
    parts += [game["steps"][i]["obs"], game["steps"][i]["action"]]
    return " ".join(parts).lower()


def leaks(thought, seen):
    # numbered objects/places in the thought that the agent has not seen yet
    return sorted({f"{a} {n}" for a, n in ENTITY.findall(thought.lower()) if f"{a} {n}" not in seen})


def teacher_messages(game, i, strict=False):
    lines = [f"Task: {game['task']}", "", "Start of the game:", " ".join(game["first_obs"].split()), ""]
    prev = game["steps"][:i]
    if prev:
        lines.append("What the agent did so far:")
        for s in prev:
            lines.append(f"> {s['action']}")
            lines.append(" ".join(s["next_obs"].split()))
        lines.append("")
    lines.append(f"Current observation: {' '.join(game['steps'][i]['obs'].split())}")
    lines.append(f"Next action: {game['steps'][i]['action']}")
    if strict:
        lines.append("\nImportant: mention only objects and places that appear above.")
    lines.append("\nThought:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def clean_thought(t):
    t = t.strip().strip('"').strip()
    t = re.sub(r"^(thought|think)\s*:\s*", "", t, flags=re.I)
    t = re.sub(r"</?think>", "", t)
    t = t.split(" > ")[0]
    return " ".join(t.split())


def load_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


class Hub:
    def __init__(self, repo):
        self.repo = repo
        if repo:
            from huggingface_hub import HfApi
            self.api = HfApi()
            self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)

    def pull(self, name, local):
        if not self.repo or os.path.exists(local):
            return
        from huggingface_hub import hf_hub_download
        try:
            p = hf_hub_download(self.repo, name, repo_type="dataset")
            os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
            with open(p) as src, open(local, "w") as dst:
                dst.write(src.read())
            print("resumed from hub:", name)
        except Exception:
            pass

    def push(self, local, name):
        if self.repo and os.path.exists(local):
            self.api.upload_file(path_or_fileobj=local, path_in_repo=name, repo_id=self.repo, repo_type="dataset")


def make_generator(model, temperature, max_tokens, dry_run=False):
    if dry_run:
        def gen(msgs_list, temp=None):
            out = []
            for m in msgs_list:
                act = re.search(r"Next action: (.*)", m[-1]["content"]).group(1)
                out.append(random.choice([f"I will {act} now.", f"Next I {act}; maybe the mug 9 is there."]))
            return out
        return gen

    import torch
    from vllm import LLM, SamplingParams
    dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"
    llm = LLM(model=model, dtype=dtype, max_model_len=8192, gpu_memory_utilization=0.9, enable_prefix_caching=True)
    tok = llm.get_tokenizer()

    def gen(msgs_list, temp=None):
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        sp = SamplingParams(temperature=temperature if temp is None else temp, top_p=0.9, max_tokens=max_tokens)
        return [o.outputs[0].text for o in llm.generate(prompts, sp, use_tqdm=False)]
    return gen


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--teacher", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--hf_repo", default="")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--push_every", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max_tokens", type=int, default=120)
    p.add_argument("--max_games", type=int, default=None)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    out_name = os.path.basename(args.out)
    hub = Hub(args.hf_repo)
    hub.pull(out_name, args.out)
    hub.push(args.inp, os.path.basename(args.inp))

    games = [g for g in load_jsonl(args.inp)
             if g.get("won", True) and not any(st["action"] == "help" for st in g["steps"])][: args.max_games]
    by_file = {g["gamefile"]: g for g in games}
    done = {(r["gamefile"], r["step"]) for r in load_jsonl(args.out)}
    # mid-game look / inventory steps are not used as SFT targets, so no thought is needed
    targets = [(g["gamefile"], i) for g in games for i, st in enumerate(g["steps"])
               if i == 0 or st["action"] not in ("look", "inventory")]
    todo = [t for t in targets if t not in done]
    total = len(targets)
    print(f"{len(games)} games, {total} steps, {len(done)} done, {len(todo)} to go")

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="alfworld-rl", name=f"rationales_{out_name.split('.')[0]}", job_type="data",
                         config=vars(args))

    gen = make_generator(args.teacher, args.temperature, args.max_tokens, args.dry_run)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, n_new, n_leak, words = time.time(), 0, 0, 0
    with open(args.out, "a") as f:
        for bi in range(0, len(todo), args.batch):
            chunk = todo[bi: bi + args.batch]
            texts = gen([teacher_messages(by_file[gf], i) for gf, i in chunk])
            rows = []
            retry = []
            for (gf, i), t in zip(chunk, texts):
                t = clean_thought(t)
                lk = leaks(t, visible_text(by_file[gf], i))
                rows.append({"gamefile": gf, "step": i, "thought": t, "leaks": lk, "retried": False})
                if lk:
                    retry.append(len(rows) - 1)
            if retry:
                again = gen([teacher_messages(by_file[rows[k]["gamefile"]], rows[k]["step"], strict=True) for k in retry],
                            temp=0.3)
                for k, t in zip(retry, again):
                    t = clean_thought(t)
                    lk = leaks(t, visible_text(by_file[rows[k]["gamefile"]], rows[k]["step"]))
                    if len(lk) < len(rows[k]["leaks"]):
                        rows[k].update(thought=t, leaks=lk)
                    rows[k]["retried"] = True
            for r in rows:
                f.write(json.dumps(r) + "\n")
                n_leak += bool(r["leaks"])
                words += len(r["thought"].split())
            f.flush()
            n_new += len(rows)
            done_now = len(done) + n_new
            rate = n_new / (time.time() - t0)
            print(f"{done_now}/{total} | {rate:.1f}/s | leaks {n_leak / n_new:.1%} | avg {words / n_new:.1f} words")
            if run:
                run.log({"done": done_now, "per_sec": rate, "leak_rate": n_leak / n_new, "avg_words": words / n_new})
            if (bi // args.batch + 1) % args.push_every == 0:
                hub.push(args.out, out_name)

    hub.push(args.out, out_name)
    rows = load_jsonl(args.out)
    print(f"finished: {len(rows)} thoughts, {sum(bool(r['leaks']) for r in rows)} still flagged")
    if run:
        run.summary["thoughts"] = len(rows)
        run.summary["flagged"] = sum(bool(r["leaks"]) for r in rows)
        run.finish()


if __name__ == "__main__":
    main()
