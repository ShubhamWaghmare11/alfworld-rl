# Research log

What we expected, what we ran, what came out, and what we concluded, in order. Wrong turns are kept. The README has the clean version.

Unless noted: valid_unseen (134 games), greedy decoding, 50-step limit.

## Dec 1: baselines

Expected the instruct model to do something with a clear prompt. Zero-shot Qwen2.5-1.5B-Instruct: 3.0%. Two expert games of the same task type in the prompt (2-shot): 0.0%. Few-shot stopped it inventing places but tripled the location loops ("go to X" while already at X).

Concluded: prompting won't get a 1.5B model anywhere here, imitation is needed.

## Dec 1-3: expert data and rationales

Collected 1,500 games from ALFWorld's hand-coded expert on the train split.

We first assumed the expert knows where every object is. Reading its code showed it doesn't: it searches receptacles in an order taken from a prior table of where each object type usually is. So its trajectories include real search, which is what we want the model to learn.

Rationales v1 (Qwen2.5-14B writes a thought for each expert action) read vague ("I need to find the object"). v2 asks the teacher to track state: what the agent knows, what it already checked, why this action. Added a leak check (thought mentions an object not seen yet) and a false-visit check (claims a place was checked when it wasn't). The false-visit check flagged negations at first ("haven't checked the drawer"), fixed with a negation pattern.

## Dec 4: SFT

Loss on the answer only, history of the last 3 steps. 3.0% → 91.8% (123/134), 20.2 steps.

The number looked too good next to GiGPO's 86.7%, so we checked for a mistake. The settings differ: GiGPO reports no-SFT RL, on the seen split, sampling at 0.4. Not comparable.

## Dec 5: SFT failure analysis

All 11 failures run to 50 steps while revisiting the same places (9 to 27 revisits per game). Lamp and two-object tasks fail most.

Hypothesis: 3 steps of history is too short to remember what was checked.

## Dec 7: history 3 → 10

Retrained with 10 steps of history. 93.3% (125/134), 2 games better, within noise. Failed games still loop (10 to 20 revisits). Two-object tasks got slightly worse.

Concluded at the time: the model has the history but doesn't use it. (Revised on Dec 17, see below.)

## Dec 8-9: DAgger

Expected that letting the expert label the states our model actually reaches would teach recovery from loops. The SFT model played 500 train games, the expert labelled every state (22% disagreement). Retrained: 86.6%, worse than SFT, with longer loops (up to 44 revisits).

Looked at the labels in loop states: the expert mostly answers `look`. It never says the thing that matters ("don't pick up the object you already placed"), but its labels for the rest of the loop teach the loop. Retry with only disagreements and no repeated (state, label) pairs within a game: 88.1%, still worse.

Concluded: the hand-coded expert has no good answer in the states where our model fails. The problem is the expert, not the number of corrections.

## Dec 12-13: GiGPO

From the history-10 SFT model. 16 games x 8 rollouts per iteration, lr 1e-6, KL 0.01, gamma 0.95, step weight 1.

The first smoke test failed the weight-sync check (vLLM serving old weights?). The check itself was wrong: it added fixed noise of 0.02 to every weight, which broke the model, so the gap looked like a sync failure. Changed to relative noise (1% of each weight's std) compared against a same-weights baseline. Passed.

150 iterations: 99.3% (133/134), 10.1 steps, no invalid actions, no loops. Iteration 60: 97.0%, iteration 100: 98.5%. Paper setting (seen, temperature 0.4): SFT 92.1%, GiGPO 99.3%, 9.2 steps.

## Dec 13: GRPO

Question: is the gain from GiGPO's step-level credit, or from RL in general? Same run with step weight 0.

97.8% (131/134), 13.3 steps. Seen split at 0.4: 100%, 11.0 steps. Success within noise of GiGPO on both splits, steps consistently higher.

The GiGPO paper reports the gap in success (72.8% vs 86.7%) and doesn't measure steps. Why does ours move to efficiency? In the logs, iterations where all games were won give GRPO almost no update: all 8 rollouts return 10, so the episode advantage is 0. GiGPO keeps updating on those iterations because its step advantage compares actions from the same state with discounted returns, so a faster win scores higher. Share of steps with a nonzero advantage fell to 47% for GiGPO and 27% for GRPO.

We noted that "step credit gives shorter paths" is partly expected from the design. What wasn't known: after strong SFT the paper's success gap disappears and the difference shows up only as efficiency.

Not tested yet: whether the discount is the cause (planned: GiGPO with gamma = 1).

## Dec 13: behaviour analysis

Compared SFT, GRPO and GiGPO game by game.

- RL fixes all 9 SFT failures but breaks wins: GRPO loses 3 games SFT won, GiGPO 1.
- Steps on the 122 games all three won: 16.6 / 12.3 / 9.4.
- One broken game (watch in drawer 5): GiGPO never opens a drawer and repeats its tour. Hypothesis: RL prefers places where you see the contents on arrival. Checked over all games: share of trips to closed containers 32.5% (SFT) vs about 21% (both RL). Split by where the object was: RL's success gain is entirely on visible objects, 3 of the 4 RL losses are hidden-object games (12% of games). Small sample.
- Every loss in every model is a loop (9 to 24 revisits; won games about 1).

## Dec 14: are the loops caused by the window?

For each revisit, measured how long ago the earlier visit was. In lost games 86% (SFT), 97% (GRPO) and 100% (GiGPO) of revisits go to a place whose earlier visit was more than 10 steps back, so out of the prompt. Checked prompts.py: the prompt holds exactly the last 10 (action, observation) pairs.

Concluded at the time: the loops come from the window. This also contradicted the Dec 7 conclusion ("has the history but doesn't use it").

## Dec 17: causal test, 50 steps of history at eval

If the window causes the loops, showing the whole game should fix them. Same three models, history 50, no retraining.

| | history 10 | history 50 |
|---|---|---|
| SFT | 93.3% | 94.8% |
| GRPO | 97.8% | 97.8% |
| GiGPO | 99.3% | 99.3% |

The totals barely move, but game by game SFT fixes 7 of its 9 old failures and breaks 5 games it used to win. Only 2 failures are shared. GiGPO loses the same single game (the drawer one, a search problem, not memory).

SFT's new failures still loop with every earlier visit visible: long tours (13 to 17 places) and two keychain games that bounce between 2 to 3 places from step 7 (37 and 44 revisits).

Revised conclusion: the window is part of the cause (7 of 9 old loops fixed), but more history at test time is not a fix. The models were trained on 10-step histories and don't reliably use longer ones. A real fix needs training with a longer history or an explicit memory. Part of the 7-fixed / 5-broken swap may also be plain sensitivity of greedy decoding to the prompt.

## Dec 17: forgetting

Base, SFT, GRPO and GiGPO on MMLU, GSM8K (5-shot) and IFEval with lm-eval.

| | MMLU | GSM8K | IFEval (prompt, strict) |
|---|---|---|---|
| base | 60.2 | 60.2 | 41.6 |
| SFT | 58.0 | 62.0 | 19.8 |
| GRPO | 58.5 | 60.7 | 20.0 |
| GiGPO | 58.6 | 62.0 | 19.4 |

All the change comes from SFT; RL adds none (KL to SFT stays under 0.07). Maths unchanged, knowledge -2 points, instruction following halved.

Hypothesis for IFEval: format takeover, the model wraps everything in `<think>`/`<action>` tags and fails strict format checks. Checked 30 prompts with saved responses: no tags at all, hypothesis rejected. Instead SFT refuses ordinary tasks the base model does, in agent-like wording ("the page doesn't exist... I'll try to find the correct information", "can't assist with quitting a job. I'll close the conversation now."), and drops easy constraints the base model follows (all lowercase). Only 5 prompts compared side by side, so this is an example, not a measurement.

## Dec 20: inside the models

Replayed all 134 SFT eval games in the environment (0 of 2,551 observations differ from the eval run), rebuilt the exact 10-step prompts and ran base, SFT, GRPO and GiGPO over them. Saved the observation log-probs and the last-token hidden state at layers 0, 4, ..., 28.

**Next-observation prediction.** Expected RL to make the agent a better predictor of the house, a small world model. The opposite: mean log-prob per observation token base -1.43, SFT -1.85, GRPO -1.89, GiGPO -1.99. Neither SFT nor RL ever trains on observations, and the general text prediction wears off. Split by situation: for base, a revisit still in the window is the easiest observation to predict (-0.74 vs -1.12 for a new place, it copies from the history). After SFT that advantage is gone (-1.48 vs -1.57). GiGPO is below SFT in every category by 0.11 to 0.23 (paired standard errors about 0.01). Exception: after `look` SFT predicts better than base.

**Refusals.** IFEval rerun with saved responses. Answers that open with a refusal: base 13, SFT 106, GRPO 97, GiGPO 93 of 541. Examples are ordinary requests (a story about a film villain, a joke fake-news article about aliens, a rap about Japanese history). On the 431 prompts neither base nor SFT refuses, strict accuracy is still 41.1% vs 22.0%, so refusals don't explain the IFEval drop: two separate effects.

**CKA.** Linear CKA on the hidden states, same states for every model. Base to SFT drops with depth (0.90 at layer 4, 0.36 at layer 24). SFT to GRPO and SFT to GiGPO stay between 0.94 and 1.00, with the small change in layers 20 to 28. Same pattern as the SFT vs DPO paper: the reward stage moves the representations very little.

**Probes.** Logistic regression on the hidden states, split by game, balanced accuracy. Right after `go to X`: new place vs revisit within the window. 0.95 to 1.00 for every model from layer 12 on, trained models slightly higher than base. Control (task type) works for all; trained models lose some of it in the late layers (0.82 to 0.94 vs 1.00 for base).

I first said the probes could show whether visits older than 10 steps are remembered. Wrong: with a 10-step prompt they aren't in the input. So reran the replay on the SFT history-50 games with 50-step prompts (again 0 mismatches). Revisits more than 10 steps back are caught 0.99 to 1.00 by SFT, GRPO and GiGPO in the middle and late layers, 0.85 to 0.94 by base. New places are called new 99% of the time.

**Do the RL models loop with the full history?** GRPO with history 50 loses the same 3 games as with 10, with 26 to 27 revisits each. GiGPO loses the same watch game but with 4 revisits over 26 distinct places (was 23 revisits over 18): it stops circling and keeps exploring, just too slowly to find the watch in a drawer.

Concluded: when an earlier visit is in the prompt, the model's hidden state marks it, even 50 steps back, and SFT and GRPO still loop with it there. The information is present but doesn't stop the choice to go back. Caveats: the probe reads the state after arriving, not at the moment of choosing; "decodable" doesn't mean "used"; one seed per model; the probes ran on SFT's game states, not on GRPO's own games.

## Dec 23-26: next-observation loss (original question 3)

After Dec 20 showed that training makes the models worse at predicting observations, asked for it directly. Decisions: loss only on the current observation (each observation trained once, and it matches the Dec 20 measurement), weight 0.5 with answer and observation losses each averaged over their own tokens, everything else as in the history-10 SFT run. RL on top only if SFT shows something.

First attempt crashed at step 200: the checkpoint upload hit the HF private storage limit again. Made the model repo public and reran; the trainers now create model repos as public.

Observation loss 1.16 → about 0.15 within 50 steps, validation action accuracy 99%. Unseen: 88.8% (119/134) vs 93.3% for plain SFT, 20.5 vs 19.0 steps, invalid 2.2% vs 0.7%. Fixes 3 of plain SFT's losses, loses 9 of its wins (6 lamp tasks). Every loss is a loop; 48% of revisits in lost games go to places still in the window (plain SFT 14%), with some very tight loops (39 revisits over 5 places).

Expected it to help, as the predictive objective did in the vision driving project. It didn't, and the new loops are on places the model can see. Guess, not tested: learning to continue templated observation text pulls the model toward describing the history rather than deciding from it. One run, one weight.

## Dec 28: three follow-ups in one pod session (RTX A6000)

Run from a written task list with the same scripts; report in results/analysis/report_dec28.md.

**Did the 0.5 model learn to predict observations?** Yes. Replaying the same 2,551 states (0 mismatches): -0.20 per observation token vs -1.85 for plain SFT, better in every category. Much of it is template (`close` and `look` reach 0.00). For this model a revisit in the window is harder to predict (-0.42) than a new place (-0.18), so even this model doesn't copy observations from its history. Concluded: the loss trained, and acting still got worse, so predicting the text and acting are separate here.

**Weight 0.1.** 125/134, same as plain SFT (5 won back, 5 lost), slightly more steps and invalid actions. Loops on places still in the window in lost games: 14% plain SFT, 40% at 0.1, 48% at 0.5. A dose pattern, but on 9, 9 and 15 lost games. Concluded for question 3: the prediction objective doesn't help acting here, neutral at best.

**Held-out task type (question 1).** Trained without heat games (3,216 of 16,433 rows dropped). Heat games: 15/23 won (plain SFT 23/23), 34.2 vs 17.4 steps. Other types unchanged (105 vs 102 wins on the other 111 games, held-out model ahead). It finds the object in 22 of 23 games and carries it to the microwave in 18; in all 8 losses it never uses `heat`. In 10 games it puts the object inside the microwave instead, and in 7 of those finds `heat` later and wins. Concluded: search and carrying transfer, the new action is found only sometimes. Caveats: fewer training steps (528 vs 674), one held-out type, heat has close neighbours (clean, cool).

Cost about $1.75 (2.5 hours on an RTX A6000). Two out-of-memory warnings in training logs were allocator retries, not failures; 48 GB is close to the limit.

## Dec 29-30: repeat runs and GiGPO with gamma = 1 (A100 PCIe)

Five runs, 150 iterations each, back to back: GiGPO with gamma = 1, two more GRPO runs, two more GiGPO runs. 28 h 15 min, no failures or restarts. Report in results/analysis/report_seeds.md.

**Does the first-run picture hold?** Yes. Success 98.3% (GRPO) vs 98.8% (GiGPO) over 3 runs, every run 131 or 133 wins. Steps 14.4 ± 2.0 vs 10.1 ± 0.3, every GiGPO run faster than every GRPO run. GRPO's step count varies a lot between runs (13.1 to 16.7), GiGPO's hardly at all.

**Gamma = 1.** Expected: same success as GiGPO, steps like GRPO. Got 99.3%, 14.9 steps, inside the GRPO range on every measure. Share of steps with a nonzero advantage at the end of training: GiGPO 42-50%, GRPO 20-25%, gamma 1 18%; gamma 1 had 9 iterations with no update, GiGPO none. Concluded: the step saving comes from the discount inside the step advantage, which keeps a signal on all-win groups. Training games still got shorter with gamma 1 (18.0 → 13.2), as with GRPO, probably because slow routes hit the 50-step limit more often.

**Correction.** The README said 27% nonzero advantage for GRPO at 120+. That came from the log before the run had finished; over iterations 120-149 it is 23%.

**Seed bug.** All seven runs have identical numbers at iteration 0. vLLM sets the global seed to 0 when it starts, and our seed was set before it started. The runs diverge from iteration 1 (GPU non-determinism changes the rollouts, then the random state that picks games), so they are real repeats with different final models, but not separate seeds, and the spread may understate seed variance. Calling them "3 runs". Fixed in src/gigpo.py: seed set after vLLM starts and passed to vLLM. The fix is untested (needs a GPU); check that iteration 0 differs between seeds next time.

## Open

- A second gamma = 1 run, and repeat runs with the seed fix.
- Train with a longer history or a "places already checked" memory and see whether the loops go away.
- Why the revisit information isn't used: a probe at decision time (does the state before acting predict a revisit?), and an intervention along the "visited" direction.
- Hold out other task types, especially ones without a close neighbour (two-object, lamp).
