# Report, RL repeat runs and GiGPO with gamma = 1 (Dec 29 and 30)

Five new RL runs, 150 iterations each: GiGPO with gamma = 1, and two more runs each of GRPO and GiGPO. All start from the history-10 SFT model. All evals: valid_unseen (134 games), greedy decoding, 50-step limit, 10 steps of history.

## Short version

1. The earlier picture holds in all three runs per method. Success is the same (98.3% vs 98.8%). GiGPO needs fewer steps (10.1 vs 14.4).
2. GiGPO with gamma = 1 keeps the success (99.3%) but takes 14.9 steps, about as many as GRPO. This supports the claim that the discount is what shortens the games. It is one run.
3. **The seed argument did not work.** Iteration 0 is identical in all seven runs. The runs drift apart after that, so they are repeats, not runs with different seeds. Details below.

## Results

Summary and per-game numbers: `seeds_all.txt`.

| run | success | avg steps | invalid | repeat | loops/game |
|---|---|---|---|---|---|
| GRPO, seed 0 | 97.8% (131) | 13.3 | 0.00% | 0.00% | 0.000 |
| GRPO, `_s1` | 97.8% (131) | 16.7 | 0.04% | 0.04% | 0.007 |
| GRPO, `_s2` | 99.3% (133) | 13.1 | 0.00% | 0.00% | 0.000 |
| GiGPO, seed 0 | 99.3% (133) | 10.1 | 0.00% | 0.00% | 0.000 |
| GiGPO, `_s1` | 97.8% (131) | 10.3 | 0.07% | 0.00% | 0.000 |
| GiGPO, `_s2` | 99.3% (133) | 9.8 | 0.15% | 0.00% | 0.000 |
| GiGPO, gamma 1 | 99.3% (133) | 14.9 | 0.00% | 0.00% | 0.000 |

Mean and std over the three runs (std with n-1):

| | success | avg steps | invalid | repeat | loops/game |
|---|---|---|---|---|---|
| GRPO | 98.3% ± 0.9 | 14.4 ± 2.0 | 0.01% ± 0.03 | 0.01% ± 0.03 | 0.002 ± 0.004 |
| GiGPO | 98.8% ± 0.9 | 10.1 ± 0.3 | 0.08% ± 0.08 | 0.00% | 0.000 |

## Does the seed-0 picture hold?

Yes.

- **Success:** no difference. The means are less than one game apart (0.5 points), and every run wins 131 or 133 games.
- **Steps:** every GiGPO run is faster than every GRPO run. The closest pair is 10.3 vs 13.1.
- **Same games:** lost games count as 50 steps, so here are the 129 games that all seven runs won. GRPO 13.6 ± 2.0, GiGPO 9.4 ± 0.1. In each of the nine GRPO and GiGPO pairings, GRPO is slower on 81 to 102 of these games and faster on 11 to 29.
- **Spread:** GiGPO's step count hardly moves between runs. GRPO's does: `grpo_s1` takes 16.7 steps, the other two about 13. So the size of the gap is uncertain, about 3 to 7 steps depending on the pair.

The extra GRPO steps are walking and opening things. On the 129 shared games, GRPO makes 7.2 to 9.0 `go to` actions per game and GiGPO 4.8 to 5.0. `grpo_s1` also opens more (1.74 per game, against 0.84 and 0.95 for the other GRPO runs).

The losses are mostly the same few games (`compare_*.txt`). All seven runs lose the watch game in room 219. One mug game is lost by three runs (`grpo`, `grpo_s1`, `gigpo_s1`). All lost games still revisit places, 14 to 33 times (`revisits_*.txt`), and most of those revisits are to places that had dropped out of the 10-step window (`revisit_distance_*.txt`).

## GiGPO with gamma = 1

| | gamma 0.95 (3 runs) | gamma 1 (1 run) | GRPO (3 runs) |
|---|---|---|---|
| success | 98.8% | 99.3% | 98.3% |
| avg steps | 9.8 to 10.3 | 14.9 | 13.1 to 16.7 |
| steps on the 129 shared games | 9.2 to 9.5 | 14.3 | 12.4 to 15.9 |
| `go to` per game | 4.8 to 5.0 | 8.3 | 7.2 to 9.0 |

Yes, gamma = 1 takes about as many steps as GRPO. It is inside the GRPO range on every row, and well outside the range of normal GiGPO. It is slower than normal GiGPO on 89 to 94 of the 129 shared games.

So the step-level advantage alone does not shorten games much. It needs the discount, which makes an earlier win worth more. This was the open question in the README.

Training games got shorter with gamma = 1 too (18.0 steps in the first 30 iterations, 13.2 in the last 30). GRPO did the same (18.0 to 12.9 for seed 0). So some shortening comes from RL in general.

## Share of steps with a nonzero advantage

Mean per block of 30 iterations, from the training logs (`train_log_seeds.txt`):

| iterations | GiGPO | GiGPO `_s1` | GiGPO `_s2` | GRPO | GRPO `_s1` | GRPO `_s2` | GiGPO gamma 1 |
|---|---|---|---|---|---|---|---|
| 0-29 | 80% | 81% | 80% | 59% | 63% | 58% | 57% |
| 30-59 | 66% | 69% | 70% | 45% | 49% | 49% | 45% |
| 60-89 | 62% | 58% | 61% | 29% | 33% | 37% | 34% |
| 90-119 | 55% | 48% | 50% | 28% | 29% | 35% | 22% |
| 120-149 | 47% | 50% | 42% | 23% | 20% | 25% | 18% |

Without the discount, GiGPO has about as little to learn from as GRPO. Two wins from the same state get the same return, whatever their length. On iterations where every training game was won, the median number of steps with a nonzero advantage is 497 to 595 for GiGPO, 111 to 314 for GRPO and 143 for gamma 1. GRPO had 3 to 6 iterations with no update at all, gamma 1 had 9, GiGPO none.

**README correction:** the README says 27% for GRPO at 120+. Over the full 120-149 range it is 23%. The 27% matches iterations 120 to 125 only, so it was probably taken before that run had finished.

## The seed argument did not work

`--seed` is set in `src/gigpo.py`, and vLLM is started right after. In this setup vLLM sets the global random seed itself, to 0. The logs of all seven runs carry this warning: "The global random seed is set to 0 [...] this may affect the random state of the Python process that launched vLLM."

The logs show the effect (end of `train_log_seeds.txt`). Iteration 0 is the same in all seven runs: 92.97% success, 17.9531 steps, 335 anchor groups. With different games that would not happen.

From iteration 1 on the runs differ. The likely reason is small numerical differences on the GPU, which change the rollouts, then the number of training samples, then the random state that picks the next games.

What this means:

- The three runs per method are real repeats: different rollouts, different updates, different final models. The spread between them is real run-to-run variation.
- They are not controlled seeds. They share the first batch of games, and passing the same seed again would not reproduce a run.
- They should be called "3 runs" and not "3 seeds" in the README or a paper.

I did not change the code. The fix is to set the seed again after vLLM has started (move `random.seed` and `torch.manual_seed` below the `VllmRollout` line), and to pass `seed=args.seed` to vLLM so that sampling differs too. I don't think the runs need repeating for the claims made here.

## Time

From `queue_log_dec30.txt` (UTC, includes eval and upload):

| run | time |
|---|---|
| `gigpo_g1` | 5 h 09 min |
| `grpo_s1` | 5 h 57 min |
| `gigpo_s1` | 5 h 46 min |
| `grpo_s2` | 5 h 43 min |
| `gigpo_s2` | 5 h 39 min |
| all five | 28 h 15 min |

Setup and the smoke test are not in the 28 h 15 min. The seed-0 runs took about 5 h 37 min (GiGPO) and 5 h 10 min (GRPO) for training alone, from the first and last timestamp in their logs. All seven runs together are about 39 GPU hours on an A100.

## Anything odd

- No run failed and none had to be resumed.
- The weight-sync check passed in the smoke test and in all five runs, with the same numbers as seed 0 (same weights 0.0020, original model 0.0062).
- The new runs used vLLM 0.36.0, the seed-0 runs 0.35.0. The package versions are not pinned. Iteration 0 still came out identical, so this looks harmless.
- The logs end with a lot of traceback lines from the game processes being shut down. The seed-0 logs have the same ones.

## Caveats

- One run with gamma = 1. GRPO shows that a single run can be 3 steps off, although the gap to normal GiGPO here is about 5.
- Three runs per method, all from the same SFT model and tested on the same 134 games. This says nothing about how much the SFT step varies.
- 131 vs 133 wins is 2 games. No claim about success differences between the RL runs.

## Commands

```
python scripts/seeds.py
python scripts/train_log.py LOG_FOLDER gigpo gigpo_s1 gigpo_s2 grpo grpo_s1 grpo_s2 gigpo_g1

R="gigpo_0shot grpo_0shot gigpo_g1_0shot"     # or the seed-0 run and one repeat
python scripts/compare_games.py $R
python scripts/revisits.py $R
python scripts/revisit_distance.py $R
python scripts/by_type.py $R
```

LOG_FOLDER is a local copy of `logs/` from the dataset Shubhamw11/alfworld-rl-data.

## New files

- `results/`: `gigpo_g1_0shot.json`, `grpo_s1_0shot.json`, `grpo_s2_0shot.json`, `gigpo_s1_0shot.json`, `gigpo_s2_0shot.json`
- `results/analysis/`: `summary_X.txt`, `compare_X.txt`, `revisits_X.txt`, `revisit_distance_X.txt`, `by_type_X.txt` for each new run X, plus `seeds_all.txt`, `train_log_seeds.txt`, `queue_log_dec30.txt` and this report
- `scripts/seeds.py`, `scripts/train_log.py`

No existing file was changed. The README is not updated. Models are in Shubhamw11/alfworld-qwen1.5b-NAME (`gigpo_g1`, `grpo_s1`, `grpo_s2`, `gigpo_s1`, `gigpo_s2`).
