"""Prompt building: system prompt, format rules, history window, optional few-shot examples."""
import json
import os
import re

SYSTEM = ("You are an expert agent in a household environment. "
          "Each turn you see your task, your recent steps, the current observation and the list of valid actions. "
          "Choose the single best next action.")

FORMAT_RULES = """Respond in exactly this format:
<think>your short reasoning, 1 to 3 sentences</think>
<action>one action copied exactly from the valid actions</action>

Example of the format:
<think>I need to find an egg. Eggs are usually kept in the fridge, so I will check there first.</think>
<action>go to fridge 1</action>"""

# expert games from the ALFWorld *train* split, 2 per task type
with open(os.path.join(os.path.dirname(__file__), "data", "fewshot_examples.json")) as f:
    EXAMPLES = json.load(f)


def thought_for(action, held):
    """Template thought for an expert action. Returns (thought, object now held)."""
    if action == "look":
        return "Let me look around first.", held
    if m := re.match(r"go to (.+)", action):
        if held:
            return f"I have the {held}. Next I go to the {m.group(1)}.", held
        return f"What I need might be at the {m.group(1)}. I will check there.", held
    if m := re.match(r"open (.+)", action):
        return f"The {m.group(1)} is closed. I will open it to look inside.", held
    if m := re.match(r"close (.+)", action):
        return f"Nothing I need is in the {m.group(1)}. I will close it and keep searching.", held
    if m := re.match(r"take (.+) from (.+)", action):
        return f"I found the {m.group(1)}. I will pick it up.", m.group(1)
    if m := re.match(r"move (.+) to (.+)", action):
        return f"I will put the {m.group(1)} in/on the {m.group(2)}.", None
    if m := re.match(r"(clean|heat|cool) (.+) with (.+)", action):
        done = "cleaned" if m.group(1) == "clean" else m.group(1) + "ed"
        return f"The task needs the {m.group(2)} {done}, so I use the {m.group(3)}.", held
    if m := re.match(r"use (.+)", action):
        return f"I will turn on the {m.group(1)} to examine the object under it.", held
    return "This is the next step of my plan.", held


def render_examples(ttype, n_shots):
    blocks = []
    for i, e in enumerate(EXAMPLES.get(ttype, [])[:n_shots]):
        lines = [f"Example {i + 1} (a solved game of the same kind):", e["room"], f"Your task is to: {e['task']}"]
        held = None
        for a, o in e["steps"]:
            th, held = thought_for(a, held)
            lines.append(f"<think>{th}</think><action>{a}</action>")
            lines.append(" ".join(o.split()))
        lines.append("(task completed)")
        blocks.append("\n".join(lines))
    if not blocks:
        return ""
    return "Here are examples of how to solve this kind of task:\n\n" + "\n\n".join(blocks) + "\n\nNow your game:\n"


def make_messages(task, history, obs, valid, step, max_steps, k=3, examples=""):
    lines = ([examples] if examples else []) + [f"Your task is to: {task}", f"Step {step + 1} of {max_steps}.", ""]
    if history:
        recent = history[-k:]
        lines.append(f"Your last {len(recent)} steps (oldest first):")
        for i, (a, o) in enumerate(recent):
            lines.append(f"> {a}")
            if i < len(recent) - 1:          # the newest result is shown below as the current observation
                lines.append(o)
        lines.append("")
    lines.append(f"Current observation: {obs}")
    lines.append("")
    lines.append("Valid actions (one per line):")
    lines.extend(f"- {v}" for v in valid)
    lines.append("")
    lines.append(FORMAT_RULES)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]
