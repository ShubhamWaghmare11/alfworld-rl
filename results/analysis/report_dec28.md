# Report, Dec 28

Three tasks in one pod session. All evals: valid_unseen (134 games), greedy decoding, 50-step limit, 10 steps of history. One seed per run.

## Short version

1. The 0.5 observation-loss model did learn to predict observations. It still acts worse than plain SFT.
2. At weight 0.1 the success rate is the same as plain SFT (125/134). The loss does not help.
3. Without heat games in training, success on heat games drops from 23/23 to 15/23. Generalisation is partial.

## Task 1: did the observation-loss model learn to predict observations?

```
python -m src.probe_states --replay sft_r0_k10_0shot --out /workspace/probe_obs \
    --models sftobs05=/workspace/checkpoints/sft_obs05/epoch2
python scripts/obs_breakdown.py sftobs05=results/probe_obs
```

The replay gave 2,551 states with 0 mismatched observations. The states file is identical to the earlier probe run (the script checks this).

Mean log-prob per observation token, closer to 0 is better:

| observation after | n | base | SFT | GRPO | GiGPO | SFT + obs 0.5 | obs 0.5 minus SFT |
|---|---|---|---|---|---|---|---|
| all | 2417 | -1.42 | -1.85 | -1.89 | -1.99 | -0.20 | +1.66 ± 0.02 |
| go to: new place | 1104 | -1.12 | -1.57 | -1.62 | -1.70 | -0.18 | +1.39 ± 0.02 |
| go to: revisit, in window | 136 | -0.74 | -1.48 | -1.51 | -1.65 | -0.42 | +1.06 ± 0.09 |
| go to: revisit, out of window | 161 | -0.98 | -1.44 | -1.47 | -1.55 | -0.17 | +1.28 ± 0.04 |
| open | 324 | -1.03 | -1.50 | -1.53 | -1.62 | -0.17 | +1.33 ± 0.03 |
| close | 270 | -2.74 | -3.62 | -3.67 | -3.85 | -0.00 | +3.62 ± 0.03 |
| take | 168 | -1.68 | -1.71 | -1.70 | -1.82 | -0.52 | +1.19 ± 0.05 |

The model predicts observations far better than every other model, in every category. So its lower success (88.8%) is not because the loss failed to train. Predicting the text well and acting well are separate here.

Part of the gain is just the template. After `close` and `look` the text is almost fixed, and the score is 0.00. The gain after `go to` a new place is also partly template, since this score does not separate the wording from which objects are there. So this does not show a model of the house.

Revisits still in the window (-0.42) are harder for this model than new places (-0.18), although the earlier visit is in the prompt. This was not looked into further.

## Task 2: observation loss at weight 0.1

```
bash scripts/run_sft_obs.sh 0.1
R="sft_r0_k10_0shot sft_obs01_0shot sft_obs05_0shot"
python scripts/compare_games.py $R
python scripts/revisits.py $R
python scripts/revisit_distance.py $R
python scripts/by_type.py $R
```

| | plain SFT | obs 0.1 | obs 0.5 |
|---|---|---|---|
| success | 93.3% (125/134) | 93.3% (125/134) | 88.8% (119/134) |
| invalid actions | 0.7% | 2.2% | 2.2% |
| avg steps | 19.0 | 19.6 | 20.5 |
| steps on the 114 games all three won | 15.9 | 16.6 | 16.4 |
| lost games: revisits to a place still in the window | 14.0% | 39.6% | 48.3% |

Weight 0.1 matches plain SFT on success. It wins 5 games plain SFT lost and loses 5 that plain SFT won. It is slightly slower and makes more invalid actions.

Every lost game still revisits places. The share of revisits to places the model can still see goes up with the weight (14%, 40%, 48%). That fits the pattern from the 0.5 run. It rests on 9, 9 and 15 lost games, so it is a hint and not a result.

The 0.5 run is 6 games below the other two. With one seed this could partly be noise.

## Task 3: held-out task type (pick_heat_then_place)

```
bash scripts/run_sft_holdout.sh pick_heat_then_place sft_noheat
python scripts/by_type.py sft_r0_k10_0shot sft_noheat_0shot
python scripts/heat_games.py sft_r0_k10_0shot sft_noheat_0shot
```

`--drop_type` removed 3,216 of 16,433 training rows. The validation rows were kept as they are, so they still include heat games. They are only used for logging. Model repo: Shubhamw11/alfworld-qwen1.5b-sft-noheat.

| task type | games | plain SFT | SFT without heat |
|---|---|---|---|
| **heat (held out)** | 23 | **23 (100.0%), 17.4 steps** | **15 (65.2%), 34.2 steps** |
| lamp | 18 | 15 (83.3%) | 17 (94.4%) |
| pick and place | 24 | 24 (100.0%) | 23 (95.8%) |
| clean | 31 | 30 (96.8%) | 31 (100.0%) |
| cool | 21 | 21 (100.0%) | 21 (100.0%) |
| two objects | 17 | 12 (70.6%) | 13 (76.5%) |
| all | 134 | 125 (93.3%) | 120 (89.6%) |

SFT does generalise to a task type it never trained on, but only partly. It wins 15 of 23 heat games without ever seeing a heat action in training. It needs about twice as many steps.

How heat games go, counted from the trajectories:

| | games | picked up the object | carried it to the microwave | put it in the microwave | used `heat` |
|---|---|---|---|---|---|
| plain SFT, won | 23 | 23 | 23 | 0 | 23 |
| without heat, won | 15 | 15 | 15 | 7 | 15 |
| without heat, lost | 8 | 7 | 3 | 3 | 0 |

The model usually finds the object. What it lacks is the heating step. In all 8 losses it never uses `heat`. In 10 of 23 games it puts the object inside the microwave at some point, which is sensible but is not how ALFWorld heats things. In 7 of those 10 it still finds the `heat` action and wins.

One lost game shows another error: the task is "put a hot cup in cabinet", and the model assumes the cup it found is already hot.

On the 111 other games the two models are close (102 vs 105 wins).

## Caveats

- One seed per run. Differences of a few games are within noise. The heat drop (8 of 23 games lost, 0 won back) is the only large one.
- 23 heat games is a small set. Several share a room, so they are not fully independent.
- The held-out run has less data, so 2 epochs are 528 steps instead of 674. The heat drop mixes "no heat games" with "fewer steps". The other task types did not drop, so the step count is probably not the cause.
- Only one task type was held out. Clean and cool games follow a similar pattern (carry the object to an appliance, then use one action), which probably helps here. Another type could behave differently.
- Heat was chosen in advance, and plain SFT wins all 23 of these games. So the comparison could only go down or stay equal.

## What went wrong or differed

- The pod had an RTX A6000 (48 GB), not an A40. Settings were unchanged.
- The first pip install failed because the image blocks system-wide installs. It was rerun with PIP_BREAK_SYSTEM_PACKAGES=1. Same packages, nothing pinned.
- No training or eval run failed or was repeated.

## Cost

- Pod: 1x RTX A6000.
- Tasks 2 and 3 took 2.2 hours together (14:19 to 16:33 UTC, `run_log_dec28.txt`). With setup, SSH access and task 1 the pod was up for a bit over 2.5 hours.
- About $1.50 at the $0.59/hr planned for an A40. The real A6000 price was not visible from the pod, so check the RunPod billing page.
- The pod is terminated.

## Files

Changed:
- `.gitignore`: ignore `results/probe_obs/acts_*.npy`
- `src/sft.py`: `--drop_type`
- `scripts/obs_breakdown.py`: extra models as `name=folder`, and an "all" row
- `scripts/revisits.py`, `scripts/revisit_distance.py`: run names from the command line

New scripts:
- `scripts/run_sft_holdout.sh`: train and eval without one task type
- `scripts/by_type.py`: success and steps per task type
- `scripts/heat_games.py`: what happens in the heat games

New results:
- `results/sft_obs01_0shot.json`, `results/sft_noheat_0shot.json`
- `results/probe_obs/`: `states.jsonl`, `obs_logp_sftobs05.npy`, `obs_ntok_sftobs05.npy` (and `acts_sftobs05.npy`, ignored by git)
- `results/analysis/obs_breakdown_sftobs.txt`, `probe_obs_log.txt`, `run_log_dec28.txt`
- `results/analysis/*_sft_obs01.txt`: compare, revisits, revisit_distance, by_type, summary
- `results/analysis/*_sft_noheat.txt`: compare, revisits, revisit_distance, by_type, summary, heat_games
- `results/analysis/report_dec28.md`

On Hugging Face: model repos `alfworld-qwen1.5b-sft-obs01` and `alfworld-qwen1.5b-sft-noheat` (public), eval files and logs in `alfworld-rl-data`.

README.md and NOTES.md were not updated. Nothing was committed.
