"""
python -m src.sft_data --expert data/expert_r0.jsonl --rationales data/rationales_r0_v2.jsonl --out data/sft_r0.jsonl
"""
import argparse
import collections
import hashlib
import json
import re

from .labels import is_target, keep_game, target
from .prompts import make_messages

ENTITY = re.compile(r"\b([a-z]+) (\d+)\b")
# "drawer 4", "drawers 1, 2, and 3", "shelves 1 through 5", "cabinets 2-4"
NUM_RUN = re.compile(r"\b([a-z]+) (\d+(?:\s*(?:,\s*and|,\s*or|,|and|or|to|through|-)\s*\d+)*)")
RANGE = re.compile(r"(\d+)\s*(?:to|through|-)\s*(\d+)")
CLAIM = re.compile(r"\b(checked|searched|looked (?:in|at|on|through)|been to|visited|ruled out|went to)\b")
CLAIM_END = re.compile(r"\b(so|but|then|next|now|since|because|which|where)\b|;")
NEGATED = re.compile(r"(n't|\bnot|\bnever)\s+(yet\s+|already\s+)?$")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_vocab(games):
    objects, places = set(), set()
    for g in games:
        for s in g["steps"]:
            for v in s["valid"]:
                if v.startswith("go to "):
                    places.add(v[6:].rsplit(" ", 1)[0])
            for text in [s["obs"], s["next_obs"], " ".join(s["valid"])]:
                objects.update(w for w, _ in ENTITY.findall(text.lower()))
    return objects, places


def singular(word, vocab):
    for cand in (word, word[:-1], word[:-2], word[:-3] + "f"):
        if cand in vocab:
            return cand
    return None


def mentions(text, vocab):
    out = set()
    for word, run in NUM_RUN.findall(text.lower()):
        noun = singular(word, vocab)
        if not noun:
            continue
        nums = [int(n) for n in re.findall(r"\d+", run)]
        r = RANGE.search(run)
        if r and len(nums) == 2 and 0 < int(r.group(2)) - int(r.group(1)) < 30:
            nums = list(range(int(r.group(1)), int(r.group(2)) + 1))
        out.update(f"{noun} {n}" for n in nums)
    return out


def seen_entities(game, i):
    parts = [game["task"], game["first_obs"]]
    for s in game["steps"][:i]:
        parts += [s["action"], s["next_obs"]]
    parts += [game["steps"][i]["obs"], target(game["steps"][i])]
    return {f"{w} {n}" for w, n in ENTITY.findall(" ".join(parts).lower())}


def visited(game, i):
    # "go to stoveburner 1" can land you facing "stoveburner 2, and stoveburner 1", both count
    out = set()
    for s in game["steps"][:i]:
        if s["action"].startswith("go to "):
            out.add(s["action"][6:])
            first = s["next_obs"].split(".")[0].lower()
            out.update(f"{w} {n}" for w, n in ENTITY.findall(first))
    return out


def claimed_checked(thought, vocab, places):
    out = set()
    for sent in re.split(r"(?<=[.!?])\s+", thought.lower()):
        m = CLAIM.search(sent)
        if not m or NEGATED.search(sent[: m.start()]):
            continue
        span = sent[m.end():]
        end = CLAIM_END.search(span)
        span = span[: end.start()] if end else span
        out.update(e for e in mentions(span, vocab) if e.rsplit(" ", 1)[0] in places)
    return out


def check(thought, game, i, vocab, places):
    if not thought or len(thought.split()) > 90:
        return "bad_length"
    if "<action>" in thought or thought.startswith(">"):
        return "format"
    if mentions(thought, vocab) - seen_entities(game, i):
        return "leak"
    if claimed_checked(thought, vocab, places) - visited(game, i):
        return "false_visit"
    return None


def is_val(gamefile, frac):
    return int(hashlib.md5(gamefile.encode()).hexdigest(), 16) % 1000 < frac * 1000


def load_games(expert_path, max_steps=50):
    games = [g for g in load_jsonl(expert_path) if keep_game(g)]
    return games, [g for g in games if len(g["steps"]) <= max_steps]


def build(expert_path, rationale_path, max_steps=50, history_k=3, val_frac=0.05):
    all_games, games = load_games(expert_path, max_steps)
    n_all = len(all_games)
    by_file = {g["gamefile"]: g for g in games}
    objects, places = build_vocab(games)

    thoughts = {(r["gamefile"], r["step"]): r["thought"] for r in load_jsonl(rationale_path)}
    rows, dropped = [], collections.Counter()
    for (gf, i), thought in thoughts.items():
        g = by_file.get(gf)
        if g is None:
            dropped["long_game"] += 1
            continue
        if not is_target(i, g["steps"][i]):
            dropped["no_target"] += 1
            continue
        thought = " ".join(thought.split(" > ")[0].split())
        reason = check(thought, g, i, objects, places)
        if reason:
            dropped[reason] += 1
            continue
        s = g["steps"][i]
        history = [(p["action"], p["next_obs"]) for p in g["steps"][:i]]
        rows.append({
            "gamefile": gf, "step": i, "type": g["type"],
            "split": "val" if is_val(gf, val_frac) else "train",
            "prompt": make_messages(g["task"], history, s["obs"], s["valid"], i, max_steps, history_k),
            "target": f"<think>{thought}</think><action>{target(s)}</action>",
        })
    rows.sort(key=lambda r: (r["gamefile"], r["step"]))
    stats = {"games_won_no_help": n_all, "games_kept": len(games), "thoughts": len(thoughts),
             "rows": len(rows), "train": sum(r["split"] == "train" for r in rows),
             "val": sum(r["split"] == "val" for r in rows), "dropped": dict(dropped)}
    return rows, stats


def token_stats(rows, model):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    lens = []
    for r in rows:
        prompt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        lens.append(len(tok(prompt + r["target"] + tok.eos_token)["input_ids"]))
    lens.sort()
    pick = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))]
    return {"tok_mean": round(sum(lens) / len(lens)), "tok_p50": pick(0.5), "tok_p95": pick(0.95),
            "tok_p99": pick(0.99), "tok_max": lens[-1], "tok_total": sum(lens)}


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--expert", required=True)
    p.add_argument("--rationales", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--history_k", type=int, default=3)
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--tokenizer", default="")
    args = p.parse_args()

    rows, stats = build(args.expert, args.rationales, args.max_steps, args.history_k, args.val_frac)
    if args.tokenizer:
        stats.update(token_stats(rows, args.tokenizer))
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(args.out.replace(".jsonl", "_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
