# expert games: the training target is the action the expert took.
# dagger games: the model played, so "action" is the model's move and "expert" is the target.


def target(step):
    return step.get("expert", step["action"])


def is_dagger(game):
    return any("expert" in s for s in game["steps"])


def keep_game(game):
    if is_dagger(game):
        return True  # the model's own game, its outcome doesn't matter, the labels come from the expert
    return game["won"] and not any(s["action"] == "help" for s in game["steps"])


def is_target(i, step):
    # mid-game look / inventory from the expert are filler, help is never a target
    t = target(step)
    return t is not None and t != "help" and (i == 0 or t not in ("look", "inventory"))
