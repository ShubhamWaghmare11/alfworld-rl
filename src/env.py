"""ALFWorld setup: the Python 3.13 TextWorld fix, environment creation, task types."""
import os
import yaml

TASK_TYPES = ["pick_and_place", "look_at_obj_in_light", "pick_clean_then_place",
              "pick_heat_then_place", "pick_cool_then_place", "pick_two_obj_and_place"]

SPLITS = {"unseen": "eval_out_of_distribution", "seen": "eval_in_distribution", "train": "train"}

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "alfworld_base_config.yaml")


def patch_textworld():
    """Python 3.13 changed locals(); TextWorld's template eval relied on the old behaviour."""
    from textworld.envs.pddl import textgen

    def _derive_fixed(self, context=None):
        context = context or self.context
        value = eval(self.expression, vars(textgen), dict(context["variables"]))
        return [textgen.TerminalSymbol(value)]

    textgen.EvalSymbol.derive = _derive_fixed


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def make_env(split="unseen", batch_size=1, config_path=DEFAULT_CONFIG):
    """Returns (env, n_games). split: 'unseen' (valid_unseen, 134 games), 'seen' or 'train'."""
    patch_textworld()
    from alfworld.agents.environment import get_environment
    tw = get_environment("AlfredTWEnv")(load_config(config_path), train_eval=SPLITS[split])
    return tw.init_env(batch_size=batch_size), tw.num_games


def task_type(gamefile):
    for t in TASK_TYPES:
        if t in gamefile:
            return t
    return "unknown"
