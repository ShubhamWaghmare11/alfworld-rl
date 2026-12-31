# alfworld-rl

RL fine-tuning of Qwen2.5-1.5B-Instruct as a household agent in ALFWorld (GRPO / GiGPO, written from scratch), plus analysis of what changes inside the model.

All numbers: valid_unseen (134 games, rooms never seen in training), greedy decoding, 50-step limit.

`NOTES.md` has the full log: each hypothesis, how it was tested, and what changed, including the conclusions that turned out wrong.

## Results so far

| run | success | invalid | repeat | loops/game | avg steps |
|---|---|---|---|---|---|
| zero-shot | 3.0% | 35.0% | 51.9% | 10.4 | 49.0 |
| 2-shot | 0.0% | 75.7% | 82.8% | 31.7 | 50.0 |
| SFT, history 3 | 91.8% | 1.0% | 0.3% | 0.0 | 20.2 |
| **SFT, history 10** | **93.3%** | 0.7% | 0.0% | 0.0 | 19.0 |
| SFT + DAgger r1 | 86.6% | 1.7% | 0.6% | 0.1 | 21.2 |
| SFT + DAgger r1 (cleaned labels) | 88.1% | 1.9% | 0.9% | 0.1 | 20.7 |
| SFT + next-observation loss (0.1) | 93.3% | 2.2% | 0.9% | 0.1 | 19.6 |
| SFT + next-observation loss (0.5) | 88.8% | 2.2% | 1.0% | 0.1 | 20.5 |
| SFT without heat games (held out) | 89.6% | 2.4% | 1.0% | 0.2 | 22.3 |
| SFT + GRPO, iter 150 (first run) | 97.8% | 0.0% | 0.0% | 0.0 | 13.3 |
| SFT + GiGPO, iter 60 | 97.0% | | | | 11.7 |
| SFT + GiGPO, iter 100 | 98.5% | | | | 9.8 |
| **SFT + GiGPO, iter 150 (first run)** | **99.3%** | 0.0% | 0.0% | 0.0 | **10.1** |
| SFT + GRPO, 3 runs (mean ± std) | 98.3% ± 0.9 | 0.01% | 0.01% | 0.0 | 14.4 ± 2.0 |
| SFT + GiGPO, 3 runs (mean ± std) | 98.8% ± 0.9 | 0.08% | 0.00% | 0.0 | 10.1 ± 0.3 |
| SFT + GiGPO, gamma 1, iter 150 | 99.3% | 0.0% | 0.0% | 0.0 | 14.9 |

Paper setting (valid_seen, 140 games, temperature 0.4), as GiGPO reports it:

| run | success | invalid | avg steps |
|---|---|---|---|
| SFT, history 10 | 92.1% | 3.0% | 19.0 |
| SFT + GRPO | 100% | 0.0% | 11.0 |
| SFT + GiGPO | 99.3% | 0.0% | 9.2 |
| GiGPO paper (Qwen2.5-1.5B, no SFT) | 86.7% | | |
| GRPO in the GiGPO paper (Qwen2.5-1.5B, no SFT) | 72.8% | | |

repeat = steps that repeat the previous action. loops = invalid "go to X" while already at X.

## SFT data

- 1,500 games played by ALFWorld's hand-coded expert on the train split. Kept the 1,207 won games that never used `help`, dropped games longer than 50 steps (1,161 left).
- Every expert action gets a short reasoning written by Qwen2.5-14B-Instruct (rationale distillation). The teacher sees the game so far and the action, and writes what the agent knows, what it already checked and why this action.
- Leak check: thoughts that mention an object the agent hasn't seen yet are dropped, and so are thoughts claiming a place was checked when it wasn't visited.
- Mid-game `look` / `inventory` steps from the expert are kept in the history but not used as targets (they are filler).
- 17,398 training rows. Target format: `<think>...</think><action>...</action>`, loss on the answer only.

## Findings

**SFT does most of the work.** 3.0% → 91.8% from imitation alone. This is not comparable to GiGPO's 86.7% (which uses no demonstrations, and reports the in-distribution split with temperature 0.4 sampling).

**All SFT failures are loops.** Every failed game hits the 50-step limit while revisiting the same places (9 to 27 revisits per failed game). Lamp and two-object tasks fail most, which are also GiGPO's weakest task types.

**A longer history doesn't fix the loops.** 3 steps → 10 steps of history: 91.8% → 93.3% (2 games, within noise). The failed games still loop (10 to 20 revisits) and two-object tasks got slightly worse (14 → 12 of 17). The analysis below shows why: the loops span more places than either window holds.

**DAgger with the hand-coded expert makes it worse.** The SFT model played 500 training games and the expert labelled every state it reached (22% disagreement). Retraining on this dropped success to 86.6%, with longer loops (up to 44 revisits). In loop states the expert usually answers `look`, so the key correction ("don't take back the object you already placed") never makes it into the data, while its labels for the rest of the loop do. A retry with only disagreements and no repeated loop states (1,159 corrections) got 88.1%, still below plain SFT. The expert is written to play its own games and has no good answer in the states where our model fails.

**GiGPO fixes what imitation couldn't.** 150 iterations from the history-10 SFT model (16 games x 8 rollouts per iteration, lr 1e-6, KL 0.01 to the SFT model, gamma 0.95, step weight 1). Unseen success 93.3% → 99.3%, games 19 → 10 steps, invalid actions and loops gone. On training games the step count dropped first (iterations 0-45), success kept creeping up until the end. KL to the SFT model stayed under 0.07.

This is not a like-for-like win over the GiGPO paper: they start from the instruct model with no demonstrations, we start from SFT on expert games with distilled reasoning. What RL adds on top of a strong SFT model here is mostly efficiency and getting rid of the loops.

**GRPO gets the same success, GiGPO gets shorter games.** Same settings, step weight 0 (episode advantage only). Over 3 runs each, unseen success is 98.3% vs 98.8% (every run wins 131 or 133 of 134 games), and steps are 14.4 vs 10.1. Every GiGPO run is faster than every GRPO run (closest pair 10.3 vs 13.1). On the 129 games all seven RL runs won: GRPO 13.6 ± 2.0 steps, GiGPO 9.4 ± 0.1. The extra GRPO steps are walking: 7.2 to 9.0 `go to` actions per game against 4.8 to 5.0. Seen split at temperature 0.4 (first runs only): 100% vs 99.3%, 11.0 vs 9.2 steps. In the paper the gap is in success (72.8% vs 86.7%, starting without SFT); starting from a 93% SFT model it moves to efficiency.

Why: once a model is good, most groups are 8 wins out of 8. All 8 get the same return, so the episode advantage is 0 and GRPO has nothing to learn from that game. It can't tell an 8-step win from a 20-step win. GiGPO's step advantage still compares actions taken from the same state, and with gamma 0.95 the action that wins sooner gets the higher return. From the training logs (share of steps with a nonzero advantage):

| iterations | GiGPO (3 runs) | GRPO (3 runs) | GiGPO, gamma 1 |
|---|---|---|---|
| 0-29 | 80-81% | 58-63% | 57% |
| 30-59 | 66-70% | 45-49% | 45% |
| 60-89 | 58-62% | 29-37% | 34% |
| 90-119 | 48-55% | 28-35% | 22% |
| 120-149 | 42-50% | 20-25% | 18% |

On iterations where every training game was won, the median number of steps with a nonzero advantage is 497 to 595 for GiGPO and 111 to 314 for GRPO (only the -0.1 invalid-action penalty can still separate two wins). GRPO had 3 to 6 iterations per run with no update at all, GiGPO none.

Step-level credit also got GiGPO to high success sooner (training success 98% vs 96% over iterations 30-59 in the first runs), but GRPO caught up. So the per-step credit that the paper argues for mainly speeds learning; when SFT has already removed most failures, what it leaves behind is shorter solutions.

**The discount is what shortens the games.** GiGPO with gamma = 1, everything else the same: 99.3% success, 14.9 steps. Success stays, the step saving is gone. It sits inside GRPO's range on every measure (14.3 steps on the 129 shared games, 8.3 `go to` per game) and is slower than normal GiGPO on 89 to 94 of those games. Without the discount, two wins from the same state get the same return whatever their length, so GiGPO has about as little to learn from as GRPO: 18% of steps with a nonzero advantage at the end of training (last column above), a median of 143 on all-win iterations, and 9 iterations with no update at all.

So on this setup the gain is not step-level credit alone but step-level credit with a discount, which keeps a signal on groups where every rollout wins. Training games still got shorter with gamma = 1 (18.0 → 13.2 steps), as they did for GRPO (18.0 → 12.9): with a 50-step limit, a slower route fails more often, so RL prefers shorter routes even without a discount. The discount adds to that.

Caveats: three runs per method and one with gamma = 1, all from the same SFT model and evaluated on the same 134 games. The runs are repeats, not separate seeds: vLLM reset the random seed to 0 at start-up, after ours was set, so all runs shared their first batch of games and diverged from iteration 1 through GPU non-determinism. The spread between runs may understate full seed variance. Fixed in `src/gigpo.py` after these runs. Per-run numbers: `results/analysis/report_seeds.md`.

## Behaviour analysis

SFT (history 10), GRPO and GiGPO compared game by game on the same 134 unseen games (greedy eval runs above, no new rollouts).

**RL fixes the SFT failures but breaks a few wins.** Both RL models win all 9 games SFT lost. GRPO loses 3 games SFT won, GiGPO loses 1 (the same game GRPO also loses).

**Efficiency on the same games.** On the 122 games all three won: SFT 16.6 steps, GRPO 12.3, GiGPO 9.4. Lost games always count 50 steps, so this is the fairer comparison than the overall averages.

**RL searches closed containers less.** Share of `go to` actions aimed at drawers, cabinets, safes, fridges, microwaves and boxes: SFT 32.5%, GRPO 20.5%, GiGPO 21.8%. `open` actions per game: 2.43, 0.97, 0.59. The shift comes from RL in general, not from GiGPO's step credit.

**That pays off when the object is in plain view and not when it is hidden.** Games split by where the object was picked up (taken from the first model that won the game):

| object | games | SFT won | GRPO won | GiGPO won | SFT steps | GRPO steps | GiGPO steps |
|---|---|---|---|---|---|---|---|
| visible (table, shelf, ...) | 118 | 110 | 117 | 118 | 18.1 | 12.0 | 9.2 |
| inside a container | 16 | 15 | 14 | 15 | 26.0 | 23.1 | 17.4 |

All of RL's success gain is on visible objects. 3 of the 4 RL losses are hidden-object games, which are 12% of the set. Example (watch in a safe, room 219): with the watch on the dresser GiGPO wins in 7 steps where SFT takes 10 (SFT checks the safe first). With the watch in drawer 5, SFT opens drawers 1 to 5 and wins in 28; GiGPO checks every shelf, table and two cabinets, never opens a drawer, and starts the same tour again at step 25. Only 16 hidden-object games, so this is a pattern to check, not a firm result.

**Every loss is a loop, and the history window is part of the cause.** Lost games revisit places 9 to 24 times; won games about once (SFT 1.4, GRPO 1.3, GiGPO 0.7). The prompt shows the last 10 steps. Revisits in lost games are almost all to places whose earlier visit had already dropped out of those 10 steps:

| | lost games: revisit to a place no longer in the window | won games |
|---|---|---|
| SFT | 86% | 32% |
| GRPO | 97% | 23% |
| GiGPO | 100% | 33% |

In lost games the model almost never returns to a place still in view, and RL makes that stricter (14% → 3% → 0%). Won-game revisits are mostly inside the window and part of the task (going back to the sink or the counter).

To test whether the window causes the loops, the same models were evaluated with 50 steps of history (the whole game), no retraining:

| | history 10 | history 50 |
|---|---|---|
| SFT | 93.3% | 94.8% |
| GRPO | 97.8% | 97.8% |
| GiGPO | 99.3% | 99.3% |

The totals hide a reshuffle. With the full history SFT wins 7 of the 9 games it lost, but loses 5 games it used to win; only 2 failures are shared. The new failures still loop with every earlier visit in view (long tours of 13 to 17 places, and two games bouncing between 2 to 3 places from step 7). GiGPO loses the same one game, which is the drawer search above, not a memory problem.

So the window is part of the cause, but showing more history at test time is not a fix: the models were trained on 10-step histories and don't reliably use longer ones. Some of the reshuffle may also be greedy decoding reacting to a different prompt. RL makes the loops rarer but doesn't remove the cause.

With history 50, GRPO loses the same 3 games as with 10, still looping (26 to 27 revisits each). GiGPO loses the same watch game, but no longer circles: 4 revisits over 26 distinct places (was 23 over 18). It keeps exploring and runs out of steps before finding the watch in a drawer.

## Forgetting

General benchmarks with lm-eval (MMLU 0-shot log-likelihood; GSM8K 5-shot and IFEval with the chat template):

| | MMLU | GSM8K | IFEval (prompt, strict) |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 60.2 | 60.2 | 41.6 |
| SFT | 58.0 | 62.0 | 19.8 |
| SFT + GRPO | 58.5 | 60.7 | 20.0 |
| SFT + GiGPO | 58.6 | 62.0 | 19.4 |

All of the change comes from SFT; RL on top adds none (KL to the SFT model stays under 0.07). Maths is unchanged, knowledge drops 2 points, instruction following halves.

The first guess was that the model now wraps answers in `<think>`/`<action>` tags and fails IFEval's strict format checks. The saved responses have no tags. Instead the SFT model refuses ordinary requests the base model answers, in agent-like wording ("the page you've mentioned doesn't exist... I'll try to find the correct information", "I can't assist with quitting a job. I'll close the conversation now."), and drops easy constraints the base model keeps (answering in all lowercase). Counted over all 541 IFEval prompts (answers that open with a refusal):

| | refusals | strict acc |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 13 | 39.9% |
| SFT | 106 | 19.4% |
| SFT + GRPO | 97 | 20.0% |
| SFT + GiGPO | 93 | 19.8% |

SFT refuses about 8 times as often, mostly harmless creative requests (a story about a film villain, a joke fake-news article about aliens, a rap about Japanese history). Refusals don't explain the whole drop: on the 431 prompts neither base nor SFT refuses, strict accuracy is 41.1% vs 22.0%. So SFT both over-refuses and follows constraints worse when it does answer. (The base number differs from the table above by 1.7 points between two vLLM runs.)

## Inside the models

The 134 SFT eval games were replayed in the environment (0 of 2,551 observations differ from the eval run) to rebuild the exact prompts, and the four models were run over the same prompts. Saved per step: the log-prob of the observation tokens, and the last-token hidden state at layers 0, 4, ..., 28.

**No world model.** How well each model predicts the observation after an action (mean log-prob per token, closer to 0 is better): base -1.43, SFT -1.85, GRPO -1.89, GiGPO -1.99. Neither SFT nor RL trains on observations, and RL adds nothing like a model of the house. For base, a revisit still in the history window is the easiest observation to predict (-0.74 vs -1.12 for a new place: it copies from the history). After SFT that advantage is gone (-1.48 vs -1.57). GiGPO is below SFT in every category, by 0.11 to 0.23 (paired standard error about 0.01).

**SFT reshapes the representations, RL barely moves them.** Linear CKA on the same states (1 = same representation):

| layer | base vs SFT | SFT vs GRPO | SFT vs GiGPO |
|---|---|---|---|
| 4 | 0.90 | 0.97 | 0.97 |
| 12 | 0.63 | 1.00 | 1.00 |
| 20 | 0.43 | 0.98 | 0.96 |
| 24 | 0.36 | 0.97 | 0.95 |
| 28 | 0.44 | 0.96 | 0.94 |

RL's change is small and sits in the last layers, and that was enough to take success from 93% to 99%.

**The model knows it has been here.** Linear probes (logistic regression, split by game, balanced accuracy) on the state right after `go to X`, new place vs revisit: 0.95 to 1.00 for every model from layer 12 on. With 50-step prompts (replaying the SFT history-50 games), revisits more than 10 steps back are also caught 0.99 to 1.00 by SFT, GRPO and GiGPO (base 0.85 to 0.94), while new places are called new 99% of the time. A task-type probe works for all models as a control.

So when the earlier visit is in the prompt, the hidden state marks it, and SFT and GRPO still loop with it there. The information is present but doesn't stop the choice to go back. The probe reads the state after arriving, not when choosing, and a probe finding something doesn't mean the model uses it; both are next to test.

## Next-observation loss

The original plan asked whether an extra next-observation prediction loss helps, as an action-conditioned prediction objective did for a vision driving agent (up to +12.9% on unseen maps). Same SFT data and settings as the history-10 model, plus a loss on the tokens of the current observation (the environment's reply to the last action): loss = answer loss + 0.5 x observation loss, each averaged over its own tokens. First steps have no previous action and get no observation loss.

The observation loss drops fast (1.16 → about 0.15 within 50 steps; the text is largely templated), and action accuracy on the validation set stays at 99%. On unseen games it does worse: 88.8% (119/134) vs 93.3% (125/134), 20.5 vs 19.0 steps, invalid actions 2.2% vs 0.7%. Game by game it fixes 3 of plain SFT's losses and loses 9 games plain SFT won, 6 of them lamp tasks. On the 116 games both won, steps are about the same (16.6 vs 16.1).

Every loss is still a loop, and they change kind: in lost games, 48% of revisits go to a place still in the 10-step window, against 14% for plain SFT, and some loops are very tight (39 revisits over 5 places, 17 over 3). The model trained to predict observations goes back to places it can see in its history, which plain SFT almost never does.

The loss did train. On the same 2,551 replayed states, the 0.5 model's observation log-prob is -0.20 per token against -1.85 for plain SFT (-1.42 for base), better in every category. Much of that is the template: after `close` and `look` it reaches 0.00. One detail: for this model a revisit still in the window is the hardest observation to predict (-0.42, against -0.18 for a new place), although the earlier visit is in the prompt. Even trained to predict observations, it doesn't copy them from its history.

A weaker weight, 0.1:

| | plain SFT | obs 0.1 | obs 0.5 |
|---|---|---|---|
| success | 93.3% (125/134) | 93.3% (125/134) | 88.8% (119/134) |
| invalid actions | 0.7% | 2.2% | 2.2% |
| avg steps | 19.0 | 19.6 | 20.5 |
| lost games: revisits to a place still in the window | 14.0% | 39.6% | 48.3% |

At 0.1 success matches plain SFT (5 games won back, 5 lost). The share of loops on places the model can still see rises with the weight, which fits the 0.5 result, but it rests on 9, 9 and 15 lost games.

So in this text setting the prediction objective doesn't help acting: neutral at 0.1, worse at 0.5, and at both weights the agent goes back to places it can see more often. Predicting the environment's text well and acting well are separate here, unlike in the vision driving project. One seed per weight.

## Held-out task type

Does SFT generalise to a task type it never trained on? Same SFT settings, with all heat games (`pick_heat_then_place`, 3,216 of 16,433 training rows) left out.

| task type | games | plain SFT | SFT without heat |
|---|---|---|---|
| **heat (held out)** | 23 | **23 (100%), 17.4 steps** | **15 (65.2%), 34.2 steps** |
| lamp | 18 | 15 | 17 |
| pick and place | 24 | 24 | 23 |
| clean | 31 | 30 | 31 |
| cool | 21 | 21 | 21 |
| two objects | 17 | 12 | 13 |
| all | 134 | 125 (93.3%) | 120 (89.6%) |

It partly generalises: 15 of 23 heat games won without ever seeing a heat action, at about twice the steps. The other task types are about unchanged: on the other 111 games plain SFT wins 102 and the held-out model 105.

What transfers and what doesn't, from the trajectories: it finds the object in 22 of 23 games and carries it to the microwave in 18. The missing piece is the new action. In all 8 losses it never uses `heat`; in 10 of the 23 games it puts the object inside the microwave instead, which is a sensible guess but not how ALFWorld heats things, and in 7 of those it later finds `heat` in the list of valid actions and wins. One loss reads "put a hot cup in cabinet" as if the cup were already hot.

Caveats: one seed, 23 heat games (several in the same room), and the held-out run trains for fewer steps (528 vs 674) because it has less data; the other task types didn't drop, so the step count probably isn't the cause. Only heat was held out; clean and cool follow a similar pattern (carry to an appliance, use one action), which likely helps here.

## Next

- A second GiGPO run with gamma = 1, and repeat runs with the seed fix to measure seed variance properly.
- Train with a memory of where the agent has been (a "places already checked" line, or a longer history) and see whether the remaining loops go away. Adding history only at test time didn't do it.
- Why the revisit information isn't used: a probe at the moment of choosing, and an intervention along the "visited" direction.
- Hold out other task types, especially ones without a close neighbour in training (the two-object or lamp tasks).

## Run

```
pip install vllm alfworld wandb huggingface_hub
export ALFWORLD_DATA=/path/to/alfworld_data
alfworld-download

python -m src.eval --run_name qwen25_1p5b_0shot
python -m src.expert --out data/expert_r0.jsonl --n_games 1500
python -m src.rationales --inp data/expert_r0.jsonl --out data/rationales_r0_v2.jsonl
python -m src.sft_data --expert data/expert_r0.jsonl --rationales data/rationales_r0_v2.jsonl --out data/sft_r0_k10.jsonl --history_k 10
python -m src.sft --data data/sft_r0_k10.jsonl --max_len 2048 --out checkpoints/sft_r0_k10
python -m src.eval --model checkpoints/sft_r0_k10/epoch2 --history_k 10 --run_name sft_r0_k10_0shot
bash scripts/run_dagger_r1.sh
bash scripts/run_gigpo.sh smoke        # checks the vllm weight swap, times one iteration
bash scripts/run_gigpo.sh gigpo 150
bash scripts/run_gigpo.sh grpo 150
bash scripts/run_gigpo.sh gigpo_g1 150     # gamma = 1
bash scripts/run_gigpo.sh grpo 150 1       # another run, saved as grpo_s1
python scripts/seeds.py                   # table over all RL runs
python scripts/train_log.py LOG_FOLDER gigpo gigpo_s1 gigpo_s2 grpo grpo_s1 grpo_s2 gigpo_g1   # advantage shares from the training logs
python -m src.eval --model checkpoints/grpo/iter_0150 --split seen --temperature 0.4 --history_k 10 --run_name grpo_seen_t04
bash scripts/run_history_eval.sh 50     # SFT, GRPO, GiGPO with 50 steps of history
bash scripts/run_forgetting.sh          # MMLU, GSM8K, IFEval for base, SFT, GRPO, GiGPO (pip install "lm_eval[ifeval]")
bash scripts/run_sft_obs.sh 0.5        # SFT + next-observation loss, then eval (also run with 0.1)
bash scripts/run_sft_holdout.sh pick_heat_then_place sft_noheat   # SFT without one task type, then eval
python scripts/by_type.py sft_r0_k10_0shot sft_noheat_0shot       # success and steps per task type
python scripts/heat_games.py sft_r0_k10_0shot sft_noheat_0shot    # what happens in the heat games
```

Behaviour analysis (reads the eval JSONs from `results/`, no GPU):

```
python scripts/compare_games.py         # which games each run lost, steps on games all runs won
python scripts/search_habits.py         # opens and trips to closed containers
python scripts/hidden_vs_visible.py     # success and steps by where the object was
python scripts/revisits.py              # revisits in lost games
python scripts/revisit_distance.py      # were revisited places still in the history window
```

Inside the models (needs a GPU for the first step, then scikit-learn on CPU; outputs in `results/analysis/`):

```
bash scripts/run_probe.sh               # replay + observation log-probs + hidden states, IFEval with saved answers
bash scripts/run_probe_k50.sh           # same with 50-step prompts on the history-50 games
python scripts/count_refusals.py
python scripts/obs_breakdown.py
python scripts/cka.py
python scripts/probes.py
python scripts/probes_k50.py
```

`--backend random` runs eval without a GPU. `--wandb` logs to W&B. `scripts/compare_runs.py <dir>` prints the table above.

Data, logs and per-game eval results: HF dataset `Shubhamw11/alfworld-rl-data`. Checkpoints: HF model repos `Shubhamw11/alfworld-qwen1.5b-*`.

Note: textworld breaks on python 3.13, `src/env.py` patches it.
