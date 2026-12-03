# ICL on RollBall with hidden rolling deceleration (RollBallDyn-v1), 2026-11-29

The question is whether ICL generalization can come from the task itself, here a hidden physical parameter, instead of a separate cue-classification problem (the earlier FMNIST cue study).

## Setup
- **Environment.** `RollBallDyn-v1` (`mani_skill/envs/tasks/tabletop/roll_ball_dyn.py`).
  - The robot pushes a ball toward an observed goal disc (radius 0.12).
  - Once released, the ball slows at a hidden constant rate, `decel = 0.5·2^u` m/s².
  - Success means the ball comes to rest inside the disc.
  - Release is detected at a tcp-to-ball gap greater than 7 cm. A re-touch after release counts as a miss.
- **u regions.**

  | region | \|u\| range | use |
  |---|---|---|
  | narrow | ≤ 0.25 | train arm "narrow" |
  | wide | ≤ 0.7 | train arm "wide" |
  | val | (0.7, 0.8] | model selection |
  | test | (0.8, 1.0] | final eval only |

  - Each region uses fixed eval seeds.
  - Each arm trains on its own region only, including every warm start, so val and test values of u are never seen in training.
- **Episodes.**
  - K=5 attempts of 100 steps each.
  - After a failed attempt the start state is restored exactly.
  - Each failed attempt writes a sparse feedback token: [final ball − goal xy, release speed, off-table, timeout] (`examples/baselines/icl/dyn_env.py`).
- **Agents.** All are trained with PPO (`examples/baselines/icl/ppo_dyn.py`).
  - **u-aware.** The policy is given the true u and gets one attempt.
  - **Markov.** The u slot is 0.
  - **ICL.** û comes from a transformer over the tokens and k/K, trained with an auxiliary MSE loss to u. It uses an asymmetric critic.
- **Warm-start chain** (same region throughout):
  1. u-aware, 40M steps on top of a v0 checkpoint;
  2. Markov, 20M steps;
  3. ICL, 30M steps at lr 1e-4.
- **Reward.** Each step pays raw potential. Success pays 1/(1−γ). An unsuccessful end pays Φ_end/(1−γ).
- All runs were on Tillicum at about 13k samples per second with 1024 envs. Eval uses 2048 episodes per region.

## Bugs fixed along the way
1. **Joint gradient clipping and a reward exploit.** Gradients for the critic and actor were clipped together, and hovering near the ball collected potential at every step, which beat striking and missing. The privileged policy never struck. Fixes:
   - clip the critic and actor gradients separately;
   - pay Φ_end/(1−γ) when an episode ends unsuccessfully.
2. **Release detection.** The fingers touch the ball at a 3–5 cm gap, so with a 2 cm threshold, "release" fired at the start of the push. Fixes:
   - raise the release threshold to 7 cm, measured each control step;
   - apply deceleration only after release.

   The runs from before this fix are kept as `*-v0` and are excluded from the plots.

## Results
Plot: `logs/plots/dyn_rollball.png`, with the numbers in `logs/plots/dyn_rollball.json`. Values are success within k attempts at k=1 → k=5. Markov and ICL are means over 3 seeds; u-aware is a single seed.

| agent (train region) | narrow | wide | val | test |
|---|---|---|---|---|
| u-aware, wide (1 shot) | 0.74 | 0.68 | 0.51 | 0.41 |
| u-aware, narrow (1 shot) | 0.74 | 0.61 | 0.29 | 0.20 |
| Markov, wide | 0.42 → 0.81 | 0.22 → 0.49 | 0.01 → 0.04 | 0.00 → 0.02 |
| Markov, narrow | 0.59 → 0.94 | 0.25 → 0.45 | 0.00 → 0.01 | 0.00 → 0.01 |
| **ICL, wide** | 0.38 → 0.98 | 0.26 → 0.93 | **0.01 → 0.74** | **0.00 → 0.46** |
| ICL, narrow | 0.70 → 1.00 | 0.28 → 0.68 | 0.00 → 0.02 | 0.00 → 0.01 |

- **Markov degrades out of range and cannot adapt.** On val and test, the final distance stays at 0.47–0.55 m on every attempt, and 10–24% of attempts roll the ball off the table.
- **ICL trained on the wide region searches.**
  - The first attempt is uninformed: on held-out u it is about 0, like Markov.
  - Its û error drops from 0.75 to 0.15 on val and from 0.9 to 0.27 on test after one attempt.
  - After 5 attempts it beats the single-shot u-aware policy on val (0.74 vs 0.51) and on test (0.46 vs 0.41).
- **ICL trained on the narrow region does not extrapolate.**
  - Within its range it is the best agent (narrow: 0.997 within 5).
  - Its û does not leave the training range: û error is about 0.54 on val and about 0.67 on test.
  - It moves the ball closer (0.47 → 0.33 m on val) but almost never succeeds.
  - This mirrors the clean-trained arm of the FMNIST study: in-context search transfers only to held-out values within about 0.1–0.3 of the training region.
- **Weakness on the first attempt.** ICL-wide gets 0.38 at k=1 on the narrow region, against 0.59 for Markov-narrow. It spends its first attempt probing rather than striking for the middle of the u range.

## Ablation: no supervised u loss (`--aux_theta 0`, 3 seeds, 2026-11-30)
- **Setup.** Same as ICL trained on the wide range (same Markov warm starts, 30M steps) except the auxiliary MSE(û, u) loss is turned off.
  - û still feeds the motor slot that the u-aware policy used for the true u. It is trained only by PPO gradients.
  - The critic still sees the true u.
  - Runs: `dyn-rollball-icl-noaux-wide-s{0,1,2}`, plotted in orange.
- **Results, success within 5 attempts:**

  | | val | test |
  |---|---|---|
  | no supervised loss | 0.75 (0.72–0.80) | 0.53 (0.46–0.62) |
  | with supervised loss | 0.74 | 0.46 |

  The no-loss arm also has a better first attempt in the narrow range: 0.51 vs 0.38.
- **The search comes from RL, not from the supervised loss.**
- **û still tracks u.** The û error after one attempt is 0.37–0.47 on val, against 0.75 when û is 0 (and 0.15 with the loss). The u-slot weights from the warm start give û a meaning, so RL pushes it toward u on its own. It just does not need to be accurate.

## Ablation: no u input anywhere in the policy (`--no_u_slot`, 3 seeds, 2026-11-30)
- **Setup.** The policy has no θ input at all.
  - The motor sees [obs, t/T_att, transformer features] for ICL and [obs, t/T_att] for Markov.
  - The chain has no u-aware stage: Markov is trained from scratch (60M steps, precision ramp 0→0.3), then ICL is warm-started from it (30M steps, lr 1e-4).
  - `theta_head` is a probe on detached features with its own optimizer group, so it never affects the policy.
  - The critic still sees u, during training only.
  - Runs: `dyn-rollball-{markov,icl}-nou-wide-s{0,1,2}`. In the plot, ICL is green and Markov is dotted light grey.
- **Results, success within 5 attempts:**

  | | val | test |
  |---|---|---|
  | ICL, no u input | **0.73** (0.44 / 0.86 / 0.88) | **0.63** (0.39 / 0.72 / 0.76) |
  | Markov from scratch, no u input | 0.19 | 0.11 |

  - Seed 0 is weaker: its Markov warm start was also the weakest (0.41 on wide vs 0.63–0.69). Seeds 1 and 2 are the best ICL runs so far.
- **No privileged structure is needed in the policy.** ICL without any u input matches the arms with a u slot on val and does better on test (0.63 vs 0.46–0.53).
- **The search encodes u implicitly.** The detached probe reads u from the features with error about 0.15 on val after one attempt (seeds 1–2), close to the supervised arm, with no u signal reaching the policy.
- **Markov from scratch generalizes better than Markov warm-started from the u-aware policy** (val 0.19 vs 0.04). It still has no adaptation: its distance is flat across attempts, so the gain is a more conservative average strike, not search.

## perf@k: the main view (2026-11-30)
Focus is now on the wide-trained arms with no u input. The other arms are ablations, plotted with `plot_dyn.py --all`.

- **Method.**
  - perf@k is the success rate of attempt k itself. Every episode runs all 5 attempts: `dyn_env.continue_on_success`, eval only, restores the start state after a success too.
  - Script: `eval_perf_dyn.py RUN...` writes `<run>/perf.json`, 2048 episodes per region, with the same (u, start) draws as the final eval.
  - Plot: `plot_dyn.py`, which defaults to `--metric perf` and writes `logs/plots/dyn_rollball_perf.png`.
  - pass@k recomputed from these rollouts matches the training-time eval.
- **Results**, perf@k at k = 1 → 2 → 5, mean of 3 seeds:

  | | train \|u\| ≤ 0.7 | val | test |
  |---|---|---|---|
  | ICL, no u input | 0.31 → 0.61 → 0.63 | 0.07 → 0.46 → 0.47 | 0.03 → 0.34 → 0.37 |
  | Markov, no u input | 0.27 → 0.27 → 0.28 | 0.06 → 0.06 → 0.06 | 0.03 → 0.02 → 0.03 |
  | u-aware oracle, 1 attempt | 0.70 | 0.50 | 0.40 |

  - Seeds 1 and 2 on their own: val 0.57–0.60 and test 0.43–0.47 from attempt 2 on, which is at or above the oracle.
  - Seed 0 reaches about 0.22 on val.
- **Markov's perf@k is flat.** Each attempt is an independent draw, so pass@k for Markov rises only through action noise.
- **ICL identifies the damping in one probe, then plateaus.** There is no further refinement after attempt 2, even though the per-attempt success is below 1. That leaves room for multi-step refinement.
- **No drop after a success.** Tokens from successful attempts were never seen in training, yet the policy repeats the successful strike: perf@k stays flat for k ≥ 2.
- **Why Markov is weak even on the training range.** u is hidden in every episode. A single blind strike covers only about ±12% of the deceleration (disc radius 0.12 at about 1 m), which is about 25% of the u range. Markov's 0.27–0.28 is at that limit, and its success falls from about 0.95 at |u| < 0.1 to about 0.3 at |u| 0.6–0.7 (seeds 1 and 2).

## ICL + observed u input, noisy in training and clean at eval (`--u_obs_noise 0.5`, 3 seeds, 2026-11-30)
- **Setup.**
  - ICL with no u slot, plus `u_obs` appended as the last motor input. In training, `u_obs = u + σ·N(0,1)` with σ ~ U(0, 0.5), drawn per episode. At eval `u_obs = u`.
  - Warm-started from `icl-nou-wide-s{s}` with a zero-initialized column, 30M steps.
  - Runs: `dyn-rollball-icl-uobs-wide-s*`, plotted in orange.
- **perf@k**, attempt 1 → attempts 2–5:

  | | val | test |
  |---|---|---|
  | seed 1 | 0.52 → 0.63–0.71 | 0.35 → 0.48–0.58 |
  | seed 2 | 0.41 → 0.54–0.57 | 0.26 → 0.39–0.43 |
  | seed 0 (weak, like its ICL init) | 0.09 → about 0.25 | 0.06 → about 0.20 |
  | mean of 3 | 0.34 → 0.49 | 0.23 → 0.37–0.40 |
  | u-aware oracle, 1 attempt | 0.50 | 0.40 |

- **Attempt 1 uses the input.** Val goes 0.06 → 0.34 and test 0.03 → 0.23.
- **Attempts 2+ combine the input with feedback.** Seed 1 is above the u-aware oracle on held-out u: 0.71 vs 0.50 on val, 0.58 vs 0.40 on test.
- **Seed 1 declines on the last attempts** (val 0.71 → 0.63, test 0.58 → 0.48). This is likely the never-trained post-success tokens: in training, a success ends the episode. The continue-on-success training (`icl-cont-wide`) addresses this.

## ICL trained with continue-on-success (`--continue_on_success`, 3 seeds, 2026-11-30)
- **Setup.**
  - The same as ICL-nou (no u slot, no u input, warm-started from `markov-nou-wide-s{s}`, 30M steps, lr 1e-4).
  - Every training episode runs all K = 5 attempts: a success pays its +1/(1−γ) and the attempt is restored.
  - Runs: `dyn-rollball-icl-cont-wide-s*`, plotted in green. Tillicum jobs 543044–543046.
- **perf@k is the same as ICL-nou.**

  | | val, attempts 2–5 | test, attempts 2–5 |
  |---|---|---|
  | seed 1, cont / nou | 0.51–0.57 / 0.57–0.60 | 0.37–0.44 / 0.39–0.46 |
  | seed 2, cont / nou | 0.54–0.58 / 0.58–0.60 | 0.42–0.46 / 0.44–0.47 |

  Seed 0 is weak in both arms, at about 0.25 on val.
- **No late-attempt decline in either arm.** ICL-nou never declined; only the uobs seed 1 did. So continue-on-success training is not needed when the policy has no u input.
- **Training tokens didn't change anything.** Post-success tokens in training change neither the precision of attempts 2+ nor attempt 1. Attempt 1 is a blind strike in both arms.

## Launched 2026-11-30 (commit 4a51ae2, Tillicum jobs 543707–543752)
Two attempts to separate "can ICL infer the unseen u" from "can the arm produce the needed strike".

1. **Far training goals** (`--train_goal_y_lo -0.95`).
   - Training goals sit 0.8–1.65 m from the ball. Eval goals are unchanged (0.8–1.3 m, same seeded draws).
   - At u = 0.7 the farthest training goals already need about the release speeds the test u = 1 goals need. Test u stays held out.
   - CEM over open-loop actions reaches ≥ 1.59 m/s (still rising after 80 iterations), so the arm can do it.
   - Runs:
     - `markov-far-s*`: init `markov-nou-wide-s*`, 40M.
     - `icl-cont-far-s*`: init `markov-far-s*`, continue-on-success, 30M.
     - `privileged-far-s0`: init `privileged-wide-s0`, 30M.
2. **Windowed (interpolation) split**, regions `win_*` in `dyn_env.REGIONS`.
   - Train |u| ∈ [0, .25] ∪ [.4, .6] ∪ [.75, 1]; val (.25, .4); test (.6, .75).
   - Every test u lies between training u's.
   - Runs:
     - `markov-win-s*`: from scratch, 60M. It cannot warm-start from `markov-nou-wide`, which saw |u| ≤ 0.7 and so the test gap.
     - `icl-cont-win-s*`: init `markov-win-s*`.
     - `privileged-win-s0`: from scratch, 80M.

### Results (2026-12-01; perf@k, plots `logs/plots/dyn_rollball_perf_{far,win}.png`)

**Far training goals**

- **Oracle.** It improves a lot.
  - Test: 0.40 → 0.56. Val: 0.50 → 0.67. Train: 0.70 → 0.83.
  - Its high-decel test strike goes 1.05 → 1.15 m/s, and the miss halves (−27 → −14 cm).
- **ICL does not improve.**
  - Test, attempts 2–5, mean of 3: 0.27–0.33, vs 0.32–0.36 with default goals. Seed 0 is weak again.
  - High-decel strike after an undershoot: seeds 1–2 reach 0.96–1.01 m/s (was 0.94–0.98). The miss shrinks a little (−20 → −15 cm), not enough to land in the 12 cm disc.
- **Markov-far (warm start).** First-strike success on test is unchanged (≈ 0.01–0.04).
- **Reading.** Far goals teach harder strikes to a policy that knows u. The blind Markov warm start plus 30M of ICL fine-tuning barely moves the strike. ICL's ceiling is now an optimization / budget limit, not the training distribution.
- Release-speed data: `logs/eval/overshoot_far.json`.

**Windowed split**

ICL is flat across regions, with no train → gap drop:

| | train windows | val gap | test gap |
|---|---|---|---|
| ICL, attempts 2–5 | 0.33–0.36 | 0.36–0.39 | 0.32–0.35 |
| Markov | 0.15 | 0.19 | 0.09 |
| Oracle | 0.62 | 0.67 | 0.63 |

- **Interpolation costs nothing.**
- **The absolute level is low.** ICL reaches about half the oracle everywhere. Markov-win (from scratch, 60M, |u| up to 1) is a weaker warm start than markov-nou-wide.

## Speed cap check (2026-11-30)
- **Policy strike.** The u-aware policy releases the ball at most about 0.98 m/s toward the goal. Feeding it u > 1 makes the strike collapse (0.54 m/s at u = 1.5).
- **Physical capability.** CEM over open-loop actions, started from that strike, reaches 1.33 m/s and was still improving.
- **Needed speed.** About 1.2–1.3 m/s for high-decel test goals.
- **Conclusion.** The cap at about 1.05 m/s is learned, not physical. All policies undershoot high-decel test goals because of it.
- Script: scratchpad `speed_cap.py`. Per-attempt signed-miss diagnostic: scratchpad `overshoot_diag.py`.

## Artifacts
- Runs: `logs/runs/dyn-rollball-{privileged,markov,icl}-{wide,narrow}-s*` (`results.json`, `checkpoints/final.pt`).
- Chain script: the session scratchpad `dyn_chain.sh`. It is the same as submitting the commands listed in the implementation doc.

## Oracle-only dropoff check on new windowed splits (2026-11-30)
Goal: find a split where the u-aware oracle drops from train to val/test, before running ICL on it.
u-aware oracle (privileged, K=1, from scratch, 80M), 2 seeds each; `eval_perf_dyn.py --regions <split>_{train,val,test}`, 2048 episodes per region.

| split | train | val | test | oracle success (s0 / s1 / mean) train → val → test |
|---|---|---|---|---|
| winA | \|u\| in [0,.2]∪[.8,1] | (.2,.35)∪(.65,.8) | (.35,.65) | .51/.60/.56 → .56/.61/.59 → .54/.62/.58 |
| winB | \|u\| in [.5,1] | (.3,.5) | <.3 (between the signs) | .60/.62/.61 → .58/.63/.61 → .53/.58/.55 |

- winA: no dropoff (test ≥ train; the train set contains the hard high-decel end).
- winB: small dropoff, ~0.06 (within the seed spread). Not used for ICL.
- Reading: the oracle maps u → strike speed smoothly and monotonically, so gaps *inside* the trained u range interpolate easily. The only shift that has produced an oracle drop so far is extrapolation past the trained strike speeds (original val/test, |u| > .7).
- No Markov/ICL runs were launched on winA/winB.

## Far-goal ICL trained longer (icl-cont-farlong, 100M total) (2026-12-01)
`icl-cont-farlong-s{0,1,2}`: init from icl-cont-far-s{s} (30M), +70M, lr 1e-4, far training goals, continue on success.
perf@k (eval_perf_dyn, 2048 episodes per region; `logs/eval/perf_dyn_farlong.log`), attempts 2-5:

| seed | val | test | test at 30M (icl-cont-far) |
|---|---|---|---|
| s0 | 0.24-0.28 | 0.16-0.18 | 0.11-0.13 |
| s1 | 0.67-0.71 | 0.50-0.60 | 0.32-0.40 |
| s2 | 0.66-0.71 | 0.51-0.58 | 0.37-0.46 |
| u-aware oracle (far goals, 1 attempt) | 0.67 | 0.56 | |

- s1/s2 reach the far-goal oracle on test by attempt 3. s0 never learned the in-context correction (as at 30M).
- Train attempt success plateaued (s1/s2 ~0.57 -> ~0.61 over the extra 70M).
- Release-speed diagnostic (`logs/eval/overshoot_farlong.json`): high-decel test strikes are still ~1.0 m/s (needed ~1.4; miss -11 to -15 cm). The gain is mostly precision: |miss| on the low-decel test side ~10 cm vs larger at 30M; the speed ceiling did not move.
- Plot: `logs/plots/dyn_rollball_perf_far.png` (`plot_dyn.py --view far`; 3-seed means are pulled down by s0).

## Second hidden factor: curve (compositional split) — launched 2026-12-01
- Env: `u2` in [-1, 1], ball heading turns at CURVE * u2 rad/s while rolling (CURVE = 0.4). Sideways drift over a 1 m roll ~0.19 m at decel 1 and ~0.38 m at decel 0.25, so the curve interacts with the decel.
- Split (dyn_env COMP): d = u1 - u2. train |d| <= .5, val .5 < |d| <= 1, test |d| > 1 (mismatched corners, outside the convex hull of the train band; each factor alone covers [-1, 1] in training). `comp_all` = whole square, a reference oracle that sees the test combinations.
- Oracle-only check (as before ICL): `privileged-comp-s{0,1}` (train band) and `privileged-compall-s{0,1}` (reference), 80M from scratch, Tillicum 545993-545996. Dropoff = privileged-comp test well below its train and below privileged-compall on test.

### Two-factor oracle check, first version (curve 0.4, train band |d| <= .5) — results
Success rate (1 attempt, 2048 episodes per region), seed 0 / seed 1 (mean):

| oracle | train | val | test (\|d\| > 1) |
|---|---|---|---|
| privileged-comp (train band) | .72 / .57 (.64) | .70 / .50 (.60) | .55 / .35 (.45) |
| privileged-compall (every combination, reference) | .58 / .62 (.60) | .59 / .60 (.59) | .49 / .51 (.50) |

- Raw train -> test drop 0.19, but the reference already drops ~0.10 on the test corners (light decel + strong curve = long curving rolls), so the held-out combinations cost only ~0.05 on average (seed 0 at the reference, seed 1 well below).

### Sharper version launched: comp2 (curve 0.6, train band |d| <= .3, same test corners)
`privileged-comp2-s{0,1}` (`--train_region comp2_train --curve 0.6`) and `privileged-comp2all-s{0,1}` (`--train_region comp_all --curve 0.6`), 80M, Tillicum 547633-547636. Code cfd5cb7 (`--curve` flag; eval_perf_dyn reads it from the run's args).

### comp2 oracle results: clear dropoff from the held-out combinations
Success rate (1 attempt, 2048 episodes per region), seed 0 / seed 1 (mean):

| oracle (curve 0.6) | train band \|d\| <= .3 | val .3-1 | test \|d\| > 1 |
|---|---|---|---|
| privileged-comp2 (train band only) | .50 / .56 (.53) | .47 / .53 (.50) | .29 / .33 (.31) |
| privileged-comp2all (every combination, reference) | .64 / .51 (.57) | .63 / .52 (.58) | .52 / .45 (.48) |

- Train -> test drop .53 -> .31; the reference drops only .57 -> .48 on the same corners, so ~0.17 of test success is lost to the held-out combinations. Both band seeds are below both reference seeds on test.
- Launched Markov -> ICL on comp2: `markov-comp2-s{0,1,2}` (no u, from scratch, 60M; 548543-548545), then `icl-cont-comp2-s{s}` (continue on success, no u, init from markov final, lr 1e-4, 100M) auto-submitted by `logs/eval/chain_comp2_icl.sh` when each Markov run finishes.

## Overview of every split tried (2026-12-01)
`plot_splits.py` -> `logs/plots/dyn_rollball_splits.png`: per split, schematic + u-aware oracle train -> test success, vs a
reference oracle trained on everything (one-factor: `privileged-all-s{0,1}`, |u| in [0,1], launched 2026-12-01, Tillicum 548653-548654; two-factor: compall / comp2all).
Oracle drop (train -> test): extrapolation -0.30, windows +0.01, winA +0.02, winB -0.06, decel×curve 0.4 -0.19 (reference -0.10), decel×curve 0.6 band .3 -0.22 (reference -0.09).

## Ball hidden after release + binary feedback, extrapolation split (launched 2026-12-01)
Motivation: in every earlier run the attempt token carried the exact final miss (ball - goal xy) and the release speed, so
the damping can be read off almost exactly (stopping distance = v^2 / 2a): ICL can become the u-aware oracle instead of
learning a reusable "hit harder / softer" operator. Now:
- `--hide_ball`: the policy sees robot state, tcp pose, goal, and the ball's position/velocity (+ tcp->ball, ball->goal)
  LIVE until the release; from the release on, the ball fields are frozen at their release-time values (it never sees
  the ball roll). Checked: obs ball fields equal the live ball before release, and stay exactly constant while the ball
  rolls ~0.9 m after it. The critic (training only) still gets the live ball state (`cs_dim` 6) and u.
  (A first variant, `--blind` = initial ball position only, was launched and cancelled before producing results.)
- Damping only acts after the release (checked 2026-12-01, `decel_check.py` in the session scratchpad): the decel hook
  never changed an unreleased ball's velocity (0 of 1024 episodes), and pre-release divergence between identical-start
  copies with decel 0.25 vs 1.0 matches a same-decel control (GPU contact noise: median 2.5e-2 vs 2.7e-2).
  The ball does not move before it is struck: idle 100 steps max 0.08 mm; oracle approach to contact max 0.3 mm.
- `--feedback binary`: token = [long, left, success, release speed, release angle, fell off, timed out]. long/left are
  relative to the initial-ball -> goal line; release speed/angle describe the strike itself (damping acts only after
  release). No metric miss distance.
- Split: original extrapolation (train |u| <= .7, val .7-.8, test .8-1), default goals.
- Runs (Tillicum): `privileged-hide-s{0,1}` (80M, reference), `markov-hide-s{0,1,2}` (no u, 60M; same `--feedback binary`
  so the critic input matches ICL's), then `icl-hide-s{s}` (continue on success, lr 1e-4, 100M, init from markov-hide)
  auto-submitted by `logs/eval/chain_hide_icl.sh`. Code ea80981.

### Results (2026-12-01; perf@k, `logs/plots/dyn_rollball_perf_hide.png`, `plot_dyn.py --view hide`)
perf@k = success rate of attempt k, all 5 attempts forced, 2048 episodes per region, seed means (ICL/Markov n=3, oracle n=2).
Evals of markov-hide-s{1,2}, privileged-hide on Tillicum (551036-551045): the local GPU was shared with another project.

| region | ICL, ball hidden + binary | earlier ICL, full obs + metric (icl-cont-wide) | Markov, hidden | oracle K=1, hidden |
|---|---|---|---|---|
| train \|u\| <= .7 | .37 .69 .74 .76 .76 | .29 .62 .65 .66 .63 | ~.30 flat | .77 |
| val .7-.8 | .03 .36 .53 .54 .54 | .04 .42 .46 .46 .46 | ~.04 flat | .61 |
| test .8-1 | .01 .22 .38 .41 .40 | .02 .32 .36 .36 .34 | ~.02 flat | .50 |

- Hiding the ball and replacing the metric miss with long/left bits did not hurt: ICL still searches and is a bit better
  from attempt 3 on (test .40 vs .34 at k=5; final distance .18 vs .22 m). Search is slower (attempt 2 test .22 vs .32),
  consistent with bits giving direction but not magnitude. Seeds vary on test (k=5: .33 / .37 / .50).
- perf@k plateaus after attempt 3 while pass@k keeps rising (test pass@5 .66). Part of this is strike noise (sampled
  actions; oracle hits only .50 on test even knowing u), part may be not retaining successes. Retention evals
  (`eval_perf_dyn.py` now writes `retain` = P(succ k+1 | succ k), `recover` = P(succ k+1 | fail k), and the per-episode
  success matrix; `--deterministic` = mean action -> `perf_det.json`) launched on Tillicum 551101-551112 for icl-hide and
  icl-cont-wide, stochastic and deterministic.

### comp2 ICL results (perf@k, `logs/plots/dyn_rollball_perf_comp2.png`, `plot_dyn.py --view comp2`)
| region | ICL (icl-cont-comp2) | Markov | oracle, band-trained | oracle, all combos |
|---|---|---|---|---|
| train \|d\| <= .3 | .14 .35 .37 .38 .38 | ~.11 flat | .53 | .57 |
| val .3-1 | .08 .24 .27 .28 .25 | ~.07 flat | .50 | .58 |
| test \|d\| > 1 | .01 .05 .05 .07 .06 | ~.02 flat | .31 | .48 |

ICL learns in-band search but almost none of it transfers to the mismatched corners (test .06 at k=5, vs band-trained
oracle .31). Even in-band it is far below the oracle: two coupled hidden factors with full-obs feedback are much harder
to search than one.

### Retention (2026-12-01; Tillicum 551101-551112, seed means n=3, attempts 2-5 averaged)
retain = P(success at k+1 | success at k); recover = P(success at k+1 | fail at k). "det" = mean action (`perf_det.json`).

| arm | region | retain, sampled | retain, det | recover, sampled | perf@5 sampled / det | pass@5 |
|---|---|---|---|---|---|---|
| icl-hide | train | .81 | .92 | .62 | .76 / .87 | .96 |
| icl-hide | test | .60 | .78 | .27 | .40 / .48 | .65 |
| icl-cont-wide (full obs) | train | .79 | .88 | .50 | .65 / .73 | .84 |
| icl-cont-wide (full obs) | test | .59 | .73 | .26 | .35 / .43 | .60 |

- Most of the perf@k vs pass@k gap is action sampling: with the mean action retention rises .60 -> .78 on test and
  perf@5 .40 -> .48 (the u-aware oracle's single attempt is .50). The remaining ~20% of test successes followed by a miss
  is either physics noise on marginal hits or the policy moving off a success; not yet separated (would need replaying the
  successful action sequence).
- Hidden-ball ICL retains and recovers at least as well as the full-obs ICL.

## Evaluation is deterministic from now on (2026-12-01)
All evals use the mean action (user request). `eval_perf_dyn.py` default -> `perf_det.json` (`--stochastic` -> `perf.json`),
`plot_dyn.py` reads `perf_det.json` by default; `ppo_dyn` final eval (`results.json`) is mean-action for runs from this
commit on (older `results.json` were sampled). Mean-action evals of the existing hide / full-obs / comp2 arms: Tillicum 551355-551372.

### Mean-action results (perf@k, `logs/plots/dyn_rollball_perf_{hide,comp2}.png`, `dyn_rollball_splits.png`)
| test region | k=1 | 2 | 3 | 4 | 5 | oracle K=1 (train-region trained) |
|---|---|---|---|---|---|---|
| icl-hide (ball hidden + binary), test .8-1 | .01 | .25 | .44 | .49 | .48 | .63 |
| icl-cont-wide (full obs), test | .02 | .39 | .45 | .46 | .43 | (.50 full-obs oracle) |
| markov-hide, test | .01 | .01 | .01 | .01 | .01 | |
| icl-cont-comp2, comp_test | .01 | .05 | .06 | .06 | .05 | .35 (all-combos oracle .59) |

Train region (wide): icl-hide .38 -> .87 vs oracle .88. Split overview oracle drops (mean action): extrapolation -0.28
(reference -0.15), windows -0.03, winA +0.01, winB -0.09, decel×curve 0.4 -0.20 (ref -0.08), comp2 -0.26 (ref -0.06).

## Residual ICL on a frozen u-aware oracle (launched 2026-12-01, code 402a8a0)
a = a_base + pi([obs, t, TFEnc(history), a_base]); a_base = privileged-hide-s{s%2} motor (frozen, trained on wide only)
evaluated at a fixed nominal u = 0 (`--base_u`), never the true u, so the learned part is an explicit "harder / softer
than nominal" correction from the history. Same setup as icl-hide (ball hidden after release, binary feedback, continue on
success, 100M, lr 1e-4, precision 1 from the start); residual net and critic from scratch (critic warmup 20 iters), logstd
from the base. Zero-residual start (smoke test, 256 episodes): narrow .66, wide .27, val 0, test 0 (nominal strike too
soft for high damping). Runs `icl-res-s{0,1,2}`, Tillicum 551411-551413.

### Residual ICL results (2026-12-02; mean action, perf@k, `logs/plots/dyn_rollball_perf_hide.png`)
| region | icl-res (residual on oracle at u=0) | icl-hide (plain ICL) | oracle K=1 |
|---|---|---|---|
| narrow | .53 .72 .85 .89 .89 | .69 .85 .91 .93 .92 | .91 |
| wide (train) | .28 .67 .81 .85 .84 | .38 .78 .85 .87 .87 | .88 |
| val | .00 .25 .50 .58 .56 | .04 .39 .63 .66 .64 | .74 |
| test | .00 .09 .22 .26 .24 | .01 .25 .44 .49 .48 | .63 |

- The residual learns in-range search (wide .28 -> .85, near the oracle) but extrapolates worse than plain ICL: test
  .24 vs .48 at k=5, all 3 seeds (.22/.25/.25). Retention on test is also lower (.25-.62 vs ~.78).
- By sign of u on test: residual .29 at u<0 (nominal too hard) vs .19 at u>0 (nominal too soft); plain ICL .48 / .48.
  The correction needed at |u| > .8 is larger than any seen in training (relative to the fixed u=0 base), and an
  additive per-step residual on joint actions does not extrapolate in magnitude; plain ICL appears to shift the strike
  through its own (learned) features more smoothly.

## Sparse-feedback ICL that also sees the damping (launched 2026-12-02, code 1de8424)
Same as icl-hide (ball hidden after release, binary feedback, continue on success, wide train, 100M, lr 1e-4, init from
markov-hide-s{s}), plus an observed damping input u_obs = u + sigma * N(0,1), drawn once per episode and constant over
its attempts (`--u_obs_noise sigma --u_obs_noise_fixed`; appended as the last motor input, zero-init columns):
- `icl-hide-utrue-s{0,1,2}`: sigma 0 (true u), Tillicum 555136-555139
- `icl-hide-un01-s{0,1,2}`: sigma 0.1, 555140-555142
- `icl-hide-un03-s{0,1,2}`: sigma 0.3, 555143-555145
(u in [-1, 1]; train |u| <= .7; sigma 0.1 is ~7% of the damping, 0.3 ~ 23%.)
Eval (`logs/eval/chain_uobs_eval.sh`, auto-submitted per run): mean action, true u -> `perf_det.json`; u + 0.1 N(0,1)
-> `perf_det_un0.1.json` (`eval_perf_dyn.py --u_noise 0.1`).

### 2026-12-02: training defaults to forced continuation, in-training evals report perf@k
- `ppo_dyn.py` now always runs all K attempts in training. A success pays its bonus, then the start state is restored and the episode continues, so the policy has to learn to retain a success. Before this change it needed `--continue_on_success`, which every hide-ball ICL run already used. `--stop_on_success` gives the old mode, and the old flag is accepted and ignored.
- The periodic and final evals (`results.json`) force all K attempts and use the mean action. They report:
  - `perf_at_k` (headline);
  - `success_within` (pass@k);
  - `retain` / `recover` / `retain_any`, with the same definitions as in `eval_perf_dyn.py`.
- Metric logs:
  - `eval/<reg>/first` = perf@1;
  - `eval/<reg>/last` = perf@K;
  - `eval/<reg>/success` = pass@K;
  - `train_perf{k}` = training success of attempt k.
- Checked against `eval_perf_dyn.py` on icl-hide-s0. The final eval reproduces its perf@k to within about .01 on wide, val and test.
- `results.json` written before this change holds stop-at-first-success pass@k, sampled before 2026-12-01.

### 2026-12-02: results, sparse-feedback ICL that also sees the damping
- Plots:
  - `logs/plots/dyn_rollball_perf_uobs.png` (`--view uobs`): sweep over training noise (no u input → σ .3 → .1 → clean u), true u at eval, plus the oracle.
  - `logs/plots/dyn_rollball_perf_uobs_eval.png` (`--view uobs_eval`): σ = .1 runs evaluated with true vs noisy u.
  - Data: `perf_det.json` and `perf_det_un0.1.json` per run.
- Test perf@k, mean of 3 seeds, for attempts 1–5:

| training σ | eval with true u | eval with noisy u | test retain (true u) |
|---|---|---|---|
| 0 | .72 .73 .74 .73 .74 | .69 .70 .69 .69 .69 | ~.91 |
| .1 | .58 .63 .64 .65 .64 | .56 .62 .64 .63 .62 | ~.85 |
| .3 | .21 .50 .57 .59 .53 | .21 .49 .58 .59 .52 | ~.80 |
| ICL, no u input | .01 .25 .44 .49 .48 | | |
| oracle (K = 1) | .63 | | |

- **Seeing the damping beats both the no-u ICL and the oracle on test.**
  - With the true damping in training (σ = 0), perf@1 is .72 vs the oracle's .63. This policy saw the train data plus feedback; the oracle saw only the train data.
  - Feedback barely helps the σ = 0 runs: attempts 1 and 5 are within .02 (.72 → .74).
- **More training noise means less trust in u at attempt 1 and more search.**
  - σ = .3: perf@1 .21, rising to .59 at k = 4, still under σ = 0 at every k.
  - Retention also drops with noise (.91 → .80). Attempt 5 dips for σ = .3 (.59 → .53).
- **Eval noise of .1 costs almost nothing.**
  - σ = 0: −.03 to −.05 at each k.
  - σ = .1 and σ = .3: about 0.
  - So noise-trained policies are robust to that eval noise, but they pay more for it on clean u than they gain.

#### Sensitivity of the u-input policies to errors in u (seed 1, test, n=1024, `eval_perf_dyn.py --u_noise / --u_bias`, `logs/eval/usens.sh`)
Each cell is perf@1 / perf@5. The "clean" column uses n = 2048.

| training σ | clean | noise .1 | noise .3 | noise .6 | bias −.3 | bias +.3 | bias −.6 | bias +.6 |
|---|---|---|---|---|---|---|---|---|
| 0 | .75/.77 | .73/.74 | .52/.52 | .36/.37 | .44/.48 | .49/.45 | .05/.04 | .24/.25 |
| .1 | .56/.60 | .57/.60 | .50/.55 | .41/.46 | .54/.66 | .36/.44 | .29/.48 | .27/.25 |
| .3 | .23/.58 | .23/.58 | .23/.56 | .24/.51 | .24/.59 | .25/.54 | .23/.51 | .27/.46 |

- **Eval noise of .1 is inside the policies' tolerance.** 0.1 in u is about 7% in deceleration, and |noise| < .1 in 68% of episodes. Most strikes stay within the goal disc, so the drop is only .02–.03.
- **Larger errors break the policy trained on clean u.** Noise .3 drops it from .75 to .52, and bias −.6 drops it to .05. Its curves stay flat over attempts: recovery after a failure is .03–.12, so it trusts u and ignores the feedback.
- **The σ = .3 policy is almost invariant to u errors.**
  - perf@1 is .23–.27 under every perturbation, so it barely uses u on test.
  - Its perf@5 holds at .46–.59 through feedback.
  - It beats the clean-u policy at noise .6 (.51 vs .37 at k = 5) and under either .6 bias.
- σ = .1 sits in between. Under bias −.3 or −.6 it climbs over attempts (.54 → .66, .29 → .48), so it does use the feedback when u is wrong in that direction.

### 2026-12-02: launch, the u-input ablation on the two-factor comp2 split
- **Setup** is the same as the 1-factor ablation above, moved to comp2:
  - curve 0.6, train |u1−u2| ≤ .3, val band, test `comp_test` (|u1−u2| > 1);
  - ball hidden after release, binary feedback;
  - mean-action evals.
- **New since the 1-factor runs:**
  - Training forces all K attempts. This is now the `ppo_dyn` default; the old behaviour is `--stop_on_success`.
  - Every k is logged: `eval/<reg>/perf{k}`, `pass{k}`, and in training `train_perf{k}`, `train_pass{k}`.
- **Runs (Tillicum):**
  1. `markov-hide-comp2-s{0,1,2}` (557407 / 557412 / 557417). Markov, no u, 60M steps, lr 3e-4, precision ramp 0 → .3. It is both the baseline and the init for the ICL runs.
  2. Each ICL run is `afterok` on its seed's Markov run: 100M steps, lr 1e-4, critic warmup 5, init from `markov-hide-comp2-s{s}`.
     - `icl-hide-comp2` (no u input): 557408 / 413 / 418;
     - `icl-hide-comp2-utrue` (σ = 0): 557409 / 414 / 419;
     - `icl-hide-comp2-un01` (σ = .1): 557410 / 415 / 420;
     - `icl-hide-comp2-un03` (σ = .3): 557411 / 416 / 421.
     - With the u input, the noise is `--u_obs_noise_fixed`, drawn independently per variable: u_obs = (u1, u2) + σ·N(0, I₂), once per episode.
  3. Evals run in the same job after training:
     - `eval_perf_dyn.py --regions comp2_train comp2_val comp_test`, true u;
     - for the u-input arms, also `--u_noise .1` and `--u_noise .3`, since the 1-factor check showed .1 is inside the policy's tolerance.

### 2026-12-02: launch, semantic vs physics feedback (extrapolation split, ball hidden)
Question: can ICL search with semantic feedback (did it work / which way it missed) as well as with physics feedback (how the ball slowed down, with no outcome information, RMA-style system ID), or with both?

Every token also carries the strike (release speed and angle). With one strike per attempt (a retouch fails the attempt), the token is the only channel between attempts.

| arm | `--feedback` | token |
|---|---|---|
| success (`icl-hide-fbsucc`) | `success` | success, release speed, release angle, off, timeout |
| direction (`icl-hide`, existing runs) | `binary` | long, left, success, release speed, release angle, off, timeout |
| physics (`icl-hide-fbphys`) | `physics` | ball speed .25 s and .5 s after release, release speed, release angle (no success, direction, off-table or timeout) |
| physics + direction (`icl-hide-fbbinphys`) | `binary_physics` | binary token + the two speeds |

- **Implementation.** `RollBallDyn.physics_feedback()` samples the speed at `GLIMPSE_STEPS = (5, 10)` control steps after release, using `elapsed_steps − rel_step`. A sample the ball never reached is 0.
- **Check** (Markov-hide rollouts on wide): (v_release − v(t))/t vs the true deceleration has corr 1.000 and ratio 1.02–1.03. So the physics token identifies the damping exactly after one attempt. The policy still has to map it to a strike outside the training range.
- **Recipe**, the same as `icl-hide`:
  - init from `markov-hide-s{s}`, 100M steps, lr 1e-4, critic warmup 5;
  - forced K attempts;
  - mean-action `eval_perf_dyn.py` at the end of the job.
- **`--init_from` change.** When the token width differs, the critic's first layer now copies the obs/u/t/k head and the live-ball tail, and zeroes the token columns. Before, it copied the leading columns blindly. The motor's token features start at zero as before.
- **Jobs (Tillicum):**
  - fbsucc: 557998 / 557999 / 558000;
  - fbphys: 558001 / 558002 / 558003;
  - fbbinphys: 558004 / 558005 / 558006.

### 2026-12-03: results, u-input ablation on comp2
Plots, produced by `plot_dyn.py --view comp2_uobs` / `comp2_uobs_eval`:
- `logs/plots/dyn_rollball_perf_comp2_uobs.png` (true u at eval);
- `logs/plots/dyn_rollball_perf_comp2_uobs_eval.png` (σ = .1 arm, true vs noisy u).

All numbers are mean action, seed means (n = 3), perf@1 … perf@5, with pass@5 last.

| arm | comp2_train | comp2_val | comp_test (\|u1−u2\| > 1) |
|---|---|---|---|
| Markov, no u | .21 flat (pass@5 .24) | .12 flat (.15) | .01 flat (.02) |
| ICL, no u | .26 .69 .83 .86 .87 (.96) | .15 .42 .58 .64 .63 (.80) | .03 .07 .14 .17 .15 (.26) |
| ICL + u, σ = .3 | .82 .90 .90 .91 .91 (.99) | .41 .64 .70 .72 .71 (.87) | .03 .12 .17 .18 .20 (.30) |
| ICL + u, σ = .1 | .94 flat (.99) | .80 .87 .89 .89 .87 (.98) | .30 .47 .55 .54 .50 (.72) |
| ICL + u, clean | .95 flat (.99) | .92 flat (.99) | .61 .68 .67 .67 .68 (.86) |

Noisy-u evals (u + s·N(0, I₂)), test perf@1 / perf@5:
- σ = .1 arm: at s = .1, .29 / .48 (clean .30 / .50); at s = .3, .25 / .39.
- Clean arm: at s = .1, .56 / .65; at s = .3, .34 / .44.
- σ = .3 arm: at s = .3, .05 / .18 (≈ clean).

Takeaways:
- Without u, ICL solves the in-distribution search: train .26 → .87, val .15 → .63.
- Without u, ICL barely transfers to the mismatched corners (test .03 → .15, retain .60). The comp2 test is much harder than the 1-factor extrapolation test.
- An accurate u input transfers best. The clean arm reaches .61 on the first try on test. σ = .1 also searches: .30 → .55.
- σ = .3 ≈ no u on test, so a noisy input doesn't help compositional generalization.
- As in 1D, eval noise at the training level costs almost nothing.

### 2026-12-03: results, semantic vs physics feedback
Plot: `logs/plots/dyn_rollball_perf_feedback.png` (`plot_dyn.py --view feedback`). All arms share the init, the 100M-step budget and forced continuation (`icl-hide` was trained with `--continue_on_success`).

Numbers are mean action, seed means (n = 3): perf@1 … perf@5, with pass@5 last.

| feedback | train (\|u\| ≤ .7) | val | test (.8–1) |
|---|---|---|---|
| success flag | .38 .59 .63 .68 .67 (.80) | .10 .12 .22 .30 .27 (.37) | .04 .07 .15 .19 .17 (.26) |
| direction (`icl-hide`) | .38 .78 .85 .87 .87 (.96) | .04 .39 .63 .66 .64 (.82) | .01 .25 .44 .49 .48 (.65) |
| physics (no success) | .39 .90 .91 .91 .89 (.96) | .02 .69 .73 .72 .71 (.85) | .00 .52 .56 .54 .54 (.72) |
| direction + physics | .38 .90 .90 .91 .91 (.97) | .02 .72 .74 .74 .72 (.87) | .00 .51 .56 .59 .55 (.76) |

Takeaways:
- **Physics feedback beats semantic feedback.** One attempt's two speed samples identify the damping, so attempt 2 jumps straight to its plateau: test .52 at k = 2, against .25 with direction.
- **Direction gets close only by k = 4–5** (.49), through search.
- **Success-only is far worse** (test ≤ .19). A bare hit/miss bit gives no sign for the correction.
- **Direction on top of physics adds little**: test perf@5 .55 vs .54, pass@5 .76 vs .72.
- **The physics arms plateau after k = 2** instead of refining further. Test perf stays near .55, below the 1D clean-u ICL (.73), so the mapping from the identified damping to a strike outside the training range is the bottleneck.
