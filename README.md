# alfworld-rl

Training a small language model (Qwen2.5-1.5B-Instruct) to act as a household agent in ALFWorld with reinforcement learning, using a GRPO / GiGPO loop written from scratch, then studying what RL changes inside the model.

**Status:** Week 1 done (baselines). Next: SFT on expert trajectories.

## Questions

1. **Generalization:** do prompting, SFT and RL differ on unseen games?
2. **Credit assignment:** episode-level GRPO vs per-step advantages (GiGPO-style).
3. **Prediction objective:** does an extra next-observation prediction loss help generalization?
4. **Forgetting:** how much general ability does each method cost?
5. **Representations:** how much does each method change the model internally (CKA, probes)?

## Baselines (valid_unseen, 134 games, greedy decoding)

| Run | Success | Invalid actions | Repeat rate | Location loops / game |
|---|---|---|---|---|
| Qwen2.5-1.5B, zero-shot | 3.0% | 35.0% | 51.9% | 10.4 |
| Qwen2.5-1.5B, 2-shot | 0.0% | 75.7% | 82.8% | 31.7 |

- *Repeat rate:* share of steps that repeat the previous action.
- *Location loops:* invalid "go to X" while already at X, the most common failure.
- Few-shot prompting (2 expert games of the same task type) made the 1.5B model worse: it mostly stopped inventing places, but its location loops tripled.

## Layout

```
src/
  env.py        ALFWorld setup, Python 3.13 TextWorld fix, task types
  prompts.py    system prompt, history window, few-shot examples
  parsing.py    model text -> ALFWorld command (ok / loose / not_in_list / no_tag)
  policy.py     vLLM, transformers, or random policy (random = test without a GPU)
  metrics.py    success, invalid rate, repeat rate, location loops, per task type
  eval.py       batched evaluation + command line
  data/fewshot_examples.json   2 expert games per task type (train split)
configs/alfworld_base_config.yaml
scripts/compare_runs.py   table of every saved run
scripts/show_game.py      replay one game step by step
notebooks/run_eval.ipynb  Kaggle / Colab wrapper
results/baselines/        saved runs (JSON with full trajectories)
```

## Running

```bash
pip install -r requirements.txt
export ALFWORLD_DATA=/path/to/alfworld_data && alfworld-download

python -m src.eval --run_name qwen25_1p5b_0shot                       # zero-shot baseline
python -m src.eval --run_name qwen25_1p5b_2shot --n_shots 2           # few-shot
python -m src.eval --backend random --run_name test --max_steps 3     # pipeline test, no GPU
python scripts/compare_runs.py
```

Add `--wandb` to log the summary to Weights & Biases (project `alfworld-rl`).

## Notes

- Python 3.13 breaks TextWorld's text generation (`locals()` changed); `src/env.py` patches it.
- ALFWorld leaves the agent's current location out of the valid actions, so "go to X" while at X is invalid.
