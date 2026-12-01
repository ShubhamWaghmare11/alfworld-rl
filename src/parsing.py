"""Turn the model's text into an ALFWorld command.

Statuses: ok (proper <action> tag, valid), loose (valid command, wrong format),
not_in_list (a command that isn't valid right now), no_tag (no action found).
"""
import re


def clean(a):
    return re.sub(r"\s+", " ", a).strip().strip(" .\"'*`>-").lower()


def parse_action(text, valid):
    m = re.search(r"<action>(.*?)</action>", text, re.S | re.I)
    if m:
        a = clean(m.group(1))
        return (a, "ok") if a in valid else (a, "not_in_list")
    cands = re.findall(r"<action>\s*([^<\n]+)", text, re.I) + re.findall(r"action\s*:\s*([^<\n]+)", text, re.I)
    for c in reversed(cands):
        if clean(c) in valid:
            return clean(c), "loose"
    if clean(text) in valid:
        return clean(text), "loose"
    if cands:
        return clean(cands[-1]), "not_in_list"
    return None, "no_tag"
