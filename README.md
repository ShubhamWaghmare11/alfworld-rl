# alfworld-rl

RL fine-tuning of Qwen2.5-1.5B-Instruct as a household agent in ALFWorld (GRPO / GiGPO, written from scratch), plus analysis of what changes inside the model.

## Baselines

valid_unseen, 134 games, greedy.

| run | success | invalid | repeat | loops/game |
|---|---|---|---|---|
| zero-shot | 3.0% | 35.0% | 51.9% | 10.4 |
| 2-shot | 0.0% | 75.7% | 82.8% | 31.7 |

repeat = steps that repeat the previous action. loops = invalid "go to X" while already at X.

2-shot made it worse: fewer made-up locations, but 3x more location loops.

## Run

```
pip install -r requirements.txt
export ALFWORLD_DATA=/path/to/alfworld_data
alfworld-download

python -m src.eval --run_name qwen25_1p5b_0shot
python -m src.eval --run_name qwen25_1p5b_2shot --n_shots 2
python scripts/compare_runs.py
```

`--backend random` runs the pipeline without a GPU. `--wandb` logs to W&B.

Note: textworld breaks on python 3.13, `src/env.py` patches it.
