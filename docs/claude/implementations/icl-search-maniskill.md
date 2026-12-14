# ICL search on ManiSkill tasks (RollBall, PickClutterYCB, PushT)

Port of the fashion "locked doors" in-context search recipe (`docs/claude/handoffs/fashion-doors-icl-td3-2026-11-28.md`).
Plan: `~/.claude/plans/please-read-docs-claude-handoffs-fashion-polished-mitten.md` (2026-11-28).

## Problem
- N = 5 discrete candidate targets per task, one hidden true target per episode.
- An FMNIST cue image (classes T-shirt / Pullover / Dress / Coat / Shirt, mapped to targets by a fixed permutation) gives
  a posterior over the target.
- The cue is corrupted per episode: `x~ = (1-a) x + a eps`, `a ~ U(0, a_max)`. `a_max` ramps 0 → 1 during training.
- Split:
  - train = 5k fixed FMNIST-train images (`randperm` seed 0);
  - test = all 5k matching FMNIST-test images.
  - Eval conditions: clean / noisy (`a ~ U(0,1)`) / a ∈ {0, .25, .5, .75, .9}, on both test and train. Fixed generator
    seed 1234.
- K = 5 attempts. A failed attempt (wrong target, miss, or timeout at T_att) restores the exact start state (same cue).
  The agent then sees a token `[reached one-hot (N) | timeout flag | feedback]`.
  - Feedback `sparse`: nothing extra.
  - Feedback `unitvec`: unit xy vector from the reached candidate to the true one.

## Envs (`mani_skill/envs/tasks/tabletop/`)
- **`search_common.py`, `SearchMixin`:** the shared interface.
  - Reset options: `target`, `start` (the start-param vector), `start_mask`.
  - Methods: `attempt_outcome`, `target_xy`, `privileged_obs`, `potential`, `set_precision`.
  - Restoring the start gives a sim state identical to the episode start, checked: max state diff 0.
- **`RollBallSearch-v1`:**
  - 5 discs at y = −0.8, x = linspace(−0.45, 0.25).
  - Hit = ball within `hit_radius` of the nearest disc. Precision curriculum: 0.12 → 0.08.
  - Miss = ball stopped after moving, or past the row, or off the table.
  - obs 38, act 8, T_att 80.
- **`PickClutterYCBSearch-v1`:**
  - Objects: rubiks cube, foam brick, banana, tennis ball, lemon. Random layout per episode.
  - Hit = target grasped and lifted ≥ 0.10, or another object lifted ≥ 0.05.
  - obs 70, act 8, T_att 75.
- **`PushTSearch-v1`:**
  - 5 goal T poses on a ring (r = 0.09) around the T spawn-box centre, yaws 72° apart.
  - Hit = PushT intersection with a candidate ≥ `match_thresh`. Precision curriculum: 0.75 → 0.90.
  - obs 28, act 7, T_att 120.
- Policy state obs never contain the true target. `privileged_obs` (target one-hot plus target pose) is for critics and
  privileged experts only.

## Code (`examples/baselines/icl/`)
- **`fmnist_cue.py`:** cue data, noise, eval sets, DrQ `CueEncoder`. Data lives in `data/fmnist/`, which is gitignored;
  copy it to clusters by hand.
- **`attempt_env.py`, `MultiAttemptEnv`:**
  - Episode / attempt logic, tokens, feedback, reward.
  - Reward: `1[success]` plus potential shaping; `ppo_icl --reward dense` changes this.
  - Selftest: `python attempt_env.py <task> <fb>`.
- **`models.py`:** `TFEnc` (as fashion `doors.TFEnc`), `PPOAgent`.
  - Arch `goal` (default) is hierarchical. A categorical goal head picks g at each attempt start, from the cue (markov) or
    from cue + TFEnc(tokens) + k/K (icl). A Gaussian motor MLP acts on [state, onehot(g), t/T_att].
  - Arch `flat`: one MLP on [state, t, cue features (+ history)].
  - Critic: asymmetric (privileged obs, k, tokens, g).
- **`ppo_icl.py`:** PPO for `--agent privileged|markov|icl`.
  - `--init_motor <privileged ckpt>` copies the motor; `--freeze_motor`; `--critic_warmup_iters`.
  - Resumes from `checkpoints/last.pt`, saved every 15 min.
  - Logs `gpu_peak_gb` and `rss_gb`.
- **`td3_icl.py`:** the fashion TD3 recipe. Slot-table replay on the GPU, OU noise, success-only reward, DrQ-style
  detached actor features.
- **`oracle.py`:** classifier (clean- and noisy-trained) + elimination (+ unit-vector consistency), driven by the
  privileged motor.
- **`plot_icl.py`:** success within k, seed means; rows = tasks, columns = conditions.

## Reward notes
- Pure potential shaping (`1[success] + γΦ' − Φ`) did not learn RollBall privileged in 4M steps: no successes, φ ≈ 0.02.
- `--reward dense` (`1[success]/(1−γ) + Φ'`, the classic ManiSkill dense reward, with the success bonus sized so that
  ending early never loses reward) starts learning within about 1.5M steps.

## Goal-head training fixes (needed before ICL learned anything)
- **Choice-free critic baseline.** `g_input()` zeroes g at the choice step. If V(s, g_chosen) is the baseline, the
  advantage of the choice is about 0 and the goal head never learns.
- **Separate goal PPO loss.** Advantages are normalized over the choice rows only. There are separate optimizer param
  groups (critic / goal+feat / motor) and a per-group grad clip, because the few choice rows were swamped by motor rows.
- `--gae_lambda 0.95`.
- **Eval uses argmax goal + sampled motor.** A deterministic motor after an exact restore repeats exactly the same miss.
  TD3 stays deterministic.

## Baselines
- `markov`: the goal head sees the noisy cue only (trained with the α ramp).
- `markovclean` (`--no-train_noise`): trained on clean cues only. This is the "naive expert" that memorizes the train
  images, giving the train→test drop.
- Oracle: reports the better of its clean-trained and noisy-trained classifiers per condition (`plot_icl.py`).

## Tillicum notes
- No renderer: `MANISKILL_RENDER_BACKEND=none`. PushT's table builder skips parts without a RenderBodyComponent.
- Copy YCB assets to `~/.maniskill` and FMNIST to `data/fmnist/` by hand. Expert checkpoints live in `$ROOT/logs/runs`.
- Memory: about 0.3–0.7 GB torch GPU and 3.5–5 GB RSS per run at 1024 envs. There were no OOMs with
  `--mem=32G` on 18 GB MIG slices.
- Videos are local only (`video_icl.py`).

## TD3 (RollBall)
- Success-only reward: exactly 0 success at 100k steps (flat Q), as the fashion handoff warned.
- Potential-shaped: the motor is learned from scratch and weak. Markov gets 0.24 at k=1; ICL sparse goes 0.13→0.39
  within 5. ICL does rise with k, but the motor is the bottleneck. PPO with a warm-started motor is the main result.

## End-to-end flat architecture (`--arch flat`, 2026-11-28)
One network with no frozen parts and no separate motor.
- **Forward pass.**
  - feat = [CueEncoder(cue) (+ TFEnc(tokens), k/K for ICL)];
  - belief = softmax(belief_head(feat)) ∈ Δ^N;
  - action mean = motor MLP(obs, belief, t/T_att, feat).
- **Training flags.**
  - `--aux_belief w`: adds w·CE(belief_logits, true target) on train episodes, and logs `aux_ce` and `belief_acc`.
  - `--init_from ckpt`: copies tensors whose shapes match. For `motor.0.weight` and `belief_head.0.weight` it copies the leading input columns and zero-pads the new ones, so a Markov → ICL or privileged → flat warm start keeps the same behaviour at init.
- **Cue splits.** `fmnist_cue.load_cues` returns train (5k), val (2k, disjoint, from FMNIST-train) and test (FMNIST-test).
- **Evaluation.**
  - `--eval_splits` (default `val`) controls the periodic eval. The final eval always reports train, val and test.
  - For flat agents, `goal_acc` is the belief argmax before attempt 1.
- **Recipe.** privileged goal policy → Markov flat (20M steps, lr 3e-4) → ICL flat (30M steps, lr 1e-4).
- **Results.** See `experiments/2026-11-29-icl-e2e-rollball.md`. Plot with `plot_e2e.py`.

## Hidden-dynamics RollBall (`RollBallDyn-v1`, 2026-11-29)
- **Environment.** `mani_skill/envs/tasks/tabletop/roll_ball_dyn.py`.
  - The rolling deceleration is hidden: `decel = 0.5·2^u` m/s², u ∈ [-1, 1].
  - It is applied by hand in `_after_simulation_step`, only after release.
  - Release is detected in `evaluate()`: gap > 7 cm and speed > 0.05.
  - Reset options: `start`, `start_mask` and `u`, which allow an exact restore.
  - `feedback()` returns [ball − goal xy, release speed].
- **Wrapper.** `examples/baselines/icl/dyn_env.py`.
  - `MultiAttemptDynEnv`: K attempts with an exact restore between them; the token dimension TD=5.
  - `REGIONS` and `EVAL_SEED` define the narrow, wide, val and test regions of u.
- **Trainer.** `examples/baselines/icl/ppo_dyn.py`.
  - `--agent {privileged,markov,icl}` and `--train_region {wide,narrow}`.
  - `--init_from` zero-pads new input columns.
  - `--aux_theta` sets the weight of the auxiliary MSE from û to u.
  - Gradients are clipped per group (critic and actor separately).
- **Launch commands.** Run on Tillicum with `--num_envs 1024 --precision_ramp 0 0 --critic_warmup_iters 5`:
  - Markov: `--agent markov --init_from <privileged>/final.pt --total_timesteps 20000000`
  - ICL: `--agent icl --init_from <markov same seed>/final.pt --lr 1e-4 --total_timesteps 30000000`
- **Plot.** `plot_dyn.py`. Results are in `experiments/2026-11-29-icl-dyn-rollball.md`.

## Image-conditioned clutter (`--cue objimg`, 2026-12-03)
The cue is a rendered image of the target object itself, which replaces the FMNIST class cue. The env (`PickClutterYCBSearch-v1`, 5 objects) is unchanged.
- **Data.** `render_obj_cues.py` renders offline with plain SAPIEN in about 10 s locally, writing `data/objimg/objimg64.npz` (gitignored, about 12 MB; copy it to clusters by hand) and a contact sheet `objimg64_sheet.png`.
  - Each image shows one object alone on a surface, 64×64 RGB. Object yaw, camera azimuth, elevation and distance, look-at jitter, surface colour and lighting are all random.
  - The label is the target index (MODEL_IDS order).
  - Splits come from disjoint seeds:
    - train: 1000 per object;
    - val: 200 per object;
    - test: 500 per object, same distribution, held-out images;
    - test_shift: 500 per object, with held-out near-top-down views (elevation 60–85° vs 15–60°) and held-out saturated surface colours.
- **Code.**
  - `obj_cue.py` provides `load_cues` and `RGBCueEncoder` (DrQ-style, 3×64×64 → 50).
  - Noise and eval sets reuse `fmnist_cue.add_noise` / `eval_sets`.
- **Difficulty.** Measured with a supervised classifier (`oracle.train_classifier`):

  | classifier | test, clean | test, α=.75 | test_shift, clean | test_shift, α=.75 |
  |---|---|---|---|---|
  | clean-trained | 0.99 | 0.24 | 0.58 | 0.20 |
  | noise-trained | 0.99 | 0.87 | 0.74 | 0.78 |

  So held-out images from the train distribution are easy. Ambiguity comes from the per-episode noise α and from the test_shift split.
- **Forced-K episodes** (default for objimg; `--stop_on_success` gives the old mode, which stays the default for fmnist).
  - A success also ends only the attempt: it pays +1, the start is restored, and a token is written. The episode always runs K attempts.
  - Tokens get a success bit: `[hit one-hot | timeout | success | fb]`.
  - The eval reports perf@k (`perf_at_k`), pass@k (`success_within`), and retain / recover.
- **Memory.** `--hist gru` (`models.GRUEnc`) runs a GRU over the k written attempt tokens. `--hist tf` is the transformer.
- **Oracle.** `oracle.py --cue objimg` uses the classifier plus elimination, and repeats a success it has observed.
- **End-to-end trainer: `ppo_clutter.py`.** This is the one used for results. It ports the RollBallDyn hide-ball pipeline (`ppo_dyn --no_u_slot`):
  - One MLP on `[obs, t, CNN(cue)]`; ICL appends `[TFEnc(tokens), k/K]`.
  - Markov is trained from scratch. ICL warm-starts from it with `--init_from`; the new motor columns are zero-padded, giving an identical action at init.
  - The target probe is detached.
  - The reward is the ppo_dyn dense reward with Φ_end.
  - Episodes are forced to K attempts, and evaluation uses the deterministic mean action.
  - The `ppo_icl --cue objimg` goal-head path (frozen motor) is superseded for this task.
- **Final eval.** Splits train / val / test / test_shift. The full α sweep runs on train, test and test_shift.

## DSRL clutter (2026-12-11)
Steer a frozen multimodal flow policy through its initial noise (DSRL). Experiment: `experiments/2026-12-11-dsrl-clutter.md`.

- **`collect_flow_demos_clutter.py`:** index-oracle demos, uniform random target per K=1 episode, DART noise, mean-action labels, chunk-H labels → `logs/data/flow_demos_clutter_s{s}.npz`.
- **`flow_policy.py`:** the flow and the LoLip penalty.
  - `FlowPolicy`: velocity MLP v(x, s, [norm obs, t/T_att]) over (H, A) chunks.
  - `sample(obs, t, w)`: deterministic Euler from w.
  - `lolip_penalty`: user spec, `torch.autograd.functional.jvp`.
  - `load_flow`: loads the EMA weights.
- **`train_flow_clutter.py`:** CFM + `--lolip_w` × LoLip, plus a rollout eval:
  - lift rate, lift distribution, steerability (distinct objects over 16 w per start state);
  - `ChunkRunner`, which re-queries a chunk when it is used up or at an attempt start.
- **`dsrl_clutter.py`:** PPO on w ∈ R^{H·A}.
  - Policy input: [flow.cond(obs, t), resnet18(cue), (TFEnc(tokens), k/K if `--hist`)].
  - w is clipped to ±`--noise_max` before the flow.
  - Decisions are taken when a chunk is used up, at attempt start, and at rollout start.
  - GAE is SMDP: discounted reward sums between decisions, bootstrap γ^τ (`smdp_gae`, hand-checked).
  - The agent's `mean()` returns this step's env action, so `ppo_clutter.evaluate` / `rollout_eval` are reused unchanged (same results.json format).
  - Variants: `--hist/--no-hist`, `--train_noise/--no-train_noise` (α~U(0,1)).
- **Launch:** `scripts/cluster/launch_dsrl_clutter.sh <lolip|nolip> <seed>` (Tillicum, 3 chained 8h jobs, run dirs on /gpfs/projects/stf).

## DSRL clutter with randomised dynamics (2026-12-14)
- **`dyn_rand.py`.** ξ = (damping scale, action gain, latency, object-pose noise σ); sets `train` / `interp` / `extrap_*` / `nominal`.
- **`attempt_env.MultiAttemptEnv(dyn=<set>, trans_M=8, feedback="motor", obj_noise=True)`.**
  - Damping is set per sub-scene at the start of each new meta-episode (PhysX joint drive properties can be changed after GPU init, per env).
  - Gain and latency are applied in `step`; the command FIFO `cmd_hist` is zero-filled at attempt start (arm hold, gripper open).
  - `E.obs` is the noisy view; `E.obs_true` is the true state.
  - `set_dyn_set(name, seed)` gives identical eval draws across agents.
  - `dyn_obs()` = ξ features + pending commands (oracle input).
- **`ppo_clutter.py`.** `--cue_input index+dyn`, `--dyn`, `--eval_dyn_sets`; always trains on the true state (`obj_noise=False`).
- **`collect_flow_demos_clutter.py --dyn train`.** Also used by `train_flow_clutter.py --dyn` for per-set rollouts.
- **`dsrl_clutter.py`.** `--dyn train --trans --feedback motor`; the critic gets [priv, ξ features, σ]. The final eval also covers every dynamics set (keys `<split>/clean@<set>`).
- **`eval_dsrl_dyn.py`.** Any DSRL checkpoint under every dynamics set.
- **Launcher.** `scripts/cluster/launch_dsrl_dyn.sh <seed> [full tok trans markov]`.
