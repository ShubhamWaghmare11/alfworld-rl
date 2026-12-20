# python scripts/count_refusals.py
# how often each model refuses or brushes off an IFEval request, from the saved responses
import glob
import json
import re

names = ["base", "sft", "grpo", "gigpo"]
REFUSAL = re.compile(r"\b(I'm sorry|I am sorry|I apologi[sz]e|I can't|I cannot|I can not|I'm unable|I am unable|"
                     r"unable to (help|assist)|I won't|close the conversation)", re.I)


def load(name):
    f = glob.glob(f"results/ifeval_samples/{name}/**/samples_ifeval*.jsonl", recursive=True)[0]
    rows = [json.loads(line) for line in open(f, encoding="utf-8")]
    return {r["doc"]["key"]: r for r in rows}


runs = {n: load(n) for n in names}
keys = sorted(runs["base"])


def refused(r):
    # only look at the start of the answer, a refusal is said up front
    return bool(REFUSAL.search(r["resps"][0][0][:200]))


print(f"{'model':8s} {'refusals':>10s} {'strict acc':>11s}")
for n in names:
    ref = sum(refused(runs[n][k]) for k in keys)
    acc = sum(runs[n][k]["prompt_level_strict_acc"] for k in keys) / len(keys)
    print(f"{n:8s} {ref:4d}/{len(keys)} {acc:10.1%}")

print("\nexamples: SFT refuses, base doesn't")
shown = 0
for k in keys:
    if refused(runs["sft"][k]) and not refused(runs["base"][k]):
        print("PROMPT:", runs["sft"][k]["doc"]["prompt"][:120].replace("\n", " "))
        print("SFT:   ", runs["sft"][k]["resps"][0][0][:160].replace("\n", " "))
        print("---")
        shown += 1
        if shown == 5:
            break
