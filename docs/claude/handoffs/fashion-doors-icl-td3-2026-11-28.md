# Handoff: in-context search with TD3 in continuous control (for porting to ManiSkill manipulation)

Audience: an agent in the ManiSkill repo that will build the same thing for manipulation. This note is self-contained.
The source is in the `fashion` testbed repo (`/home/willhuey/research/fashion` on the workstation). File names below
refer to that repo, and the code snippets are condensed from it.

## 1. What was shown
- **Task.** A partially observed task with a hidden goal and a small set of candidate goals:
  - an image (a FashionMNIST item) says which of 10 doors is unlocked;
  - the image is corrupted by noise, so the goal is often ambiguous;
  - the agent gets K = 10 attempts per image;
  - each attempt is a full continuous-control episode: drive a rigid rectangular body (momentum or car dynamics)
    through a narrow door.
  - After a failed attempt the body resets to the start pose and the agent gets **feedback**, which it sees on later
    attempts. Feedback types: none ("sparse"), side bit, unit vector.
- **Result.** A TD3 agent with a transformer over the history of past attempts (ICL), trained on noisy observations,
  learns to search in context:
  - On noisy test images it needs 1.4 attempts with side-bit feedback. The oracle (classifier + elimination +
    scripted controller) needs 1.28.
  - The memoryless (Markov) TD3 agent needs 7–9 attempts, because it keeps retrying the same wrong door.
- **On clean images both agents' first try is about equally good (0.83).** The difference is entirely what happens
  after a failure.
- Point-mass, momentum and car dynamics all work. A harder two-step version (enter a 2-digit code through two doors)
  did **not** train; see section 7.

## 2. Problem structure (port this, not the doors)
| doors testbed | suggested manipulation analogue |
|---|---|
| hidden goal y ∈ {0..9} = FMNIST label of a test image | which of N targets (bin, slot, peg hole, drawer, button) is correct, given by a visual cue |
| observation noise x̃ = (1−α)x + αε, ε~U(0,1), α~U(0,1) per episode | corrupt or partially occlude the cue (blur, noise, crop, distractors). The ambiguity must be real: the same cue should fit several targets |
| attempt = drive the body through door d | attempt = a full reach / insert / place on target d |
| attempt ends: door crossed (right or wrong) or T_att steps (timeout) | grasp-and-place on some target, or time limit |
| wrong / timeout → reset the body to the start pose, same image, k += 1 | reset the robot/object to the start configuration, same cue, k += 1 |
| reward +1 only for the correct door, episode ends on success | +1 on success, terminal |
| feedback token after each failure | which target was tried + optional extra signal (e.g. "correct target is left/right of the one you tried") |

Design rules that mattered:
- **The goal set is small and discrete,** and the observation alone gives a posterior over it. The search is about
  using failures to rule things out.
- **Reset to a fixed start between attempts.** This keeps attempts comparable, so each history token is a clean
  summary of one attempt.
- **Feedback strength is a knob.** Sparse (only "wrong") is the hardest. A one-bit side signal was the sweet spot
  (near-oracle). Full direction almost identifies the goal.
- **Timeouts must be informative-free.** A timeout token has the door one-hot zeroed and a timeout flag set. A
  feedback-less timeout is the main failure mode with sparse feedback (section 6).

## 3. Train / test splits and observation noise
- **Train:** a fixed 10k subset of FMNIST train, `torch.randperm(60000, generator=manual_seed(0))[:10000]`.
- **Test:** the official 10k test set. The label → goal mapping is identical.
  - Generalization to unseen cues is what's measured. Train-set numbers are reported too, because they reveal memorization.
- **Noise:** α is drawn once per episode (all K attempts see the same noisy image), α ~ U(0, α_max).
- **Noise curriculum (required):** α_max ramps 0 → 1 between env steps 5k and 30k (`--noise-ramp 5000 30000`).
  - With full noise from step 0, neither agent ever picks up image features: train success stays at the exploration
    level and Q ≈ 0.
  - Clean training alone learns quickly but generalizes worse (below).
- **Eval conditions** (`fmnist_fixed.noisy_sets`), with a fixed generator seed (1234) so every agent sees identical
  noisy images:
  - `clean` (α = 0);
  - `noisy` (α ~ U(0,1));
  - a sweep α ∈ {0, .25, .5, .75, .9};
  - each on the test set and on the train subset.
- **Why train with noise.** Noise is what makes the agent use the history:
  - Clean-trained ICL memorizes train: 0.999 first try on train, but only 0.93 solved on clean test, and it searches
    poorly on noisy test.
  - Noise-trained ICL reaches 0.996 on clean test, near the oracle.
  - In the original guessing game, ICL without training noise did no better than a single-pass classifier.
- **For ManiSkill:**
  - Hold out cue instances (object meshes, textures, images) for test, not just seeds.
  - Use the same per-episode corruption with a curriculum.
  - Keep a fixed-seed eval set.

## 4. The ICL agent
Inputs to the critic trunk z (the actor reads the same z, detached):
```
z = [ img_feat(x̃) (50, DrQ CNN, trained by critic loss only),
      body state  (x, y scaled to [-1,1], sin θ, cos θ, vx/vmax, vy/vmax, ω/ωmax),
      t / T_att   (time within the current attempt — needed, the attempt limit is part of the task),
      k / K       (attempt index),
      TFEnc(tokens[:k]) (64) ]
token_j = [ door one-hot (10) | timeout flag (1) | feedback vector (0 sparse / 1 side / 2 dir) ]
```
- **TFEnc** (`doors.TFEnc`):
  - Linear(token_dim → 64), a learned CLS token, learned positional embeddings for K + 1 slots;
  - a 2-layer pre-norm TransformerEncoder (4 heads, ff 256, no dropout);
  - padding mask for slots > k; output = the CLS vector.
  - Raw tokens only. There is no hand-built "doors ruled out" mask: the agent learns what to remember.
- **Markov baseline:** the same network without k/K and TFEnc.
  - It cannot know it already tried a door, so after a reset it repeats the same attempt. That is the expected
    failure and what the plots show.
- **Termination semantics:**
  - ICL: terminal at success or after the K-th failure. It observes k, so the episode end is part of its state.
  - Markov: terminal only at success. The K limit is a time limit it can't observe, so it bootstraps through it.
  - A wrong attempt is not terminal for either: the transition goes to the start state with k + 1.
- **Actions:** tanh actor. 3-d (momentum: thrust x, y, torque) or 2-d (car: throttle, steer).

## 5. TD3 recipe (`train_car.py`)
- **Environment and budget:**
  - Vectorized torch env, N = 256 parallel episodes, 100k vectorized steps (25.6M transitions).
  - 2 critic updates per env step, batch 512, Adam 3e-4.
  - γ = 0.98 per control step (0.97 on the point mass).
- **TD3 core:**
  - twin Q heads; target heads and target actor by Polyak averaging (τ 0.005);
  - target policy smoothing 0.2 (clip 0.5); actor updated every 2 critic updates.
  - DrQ-v2 style: the encoder and transformer get gradients only from the critic loss, and the actor uses detached
    features.
- **Replay with histories:**
  - Store each episode once in a slot table: noisy image as uint8, plus a K × token_dim token array filled in as
    attempts fail.
  - Each transition row stores (slot, s, t, k, a, r, s', t', k', term).
  - At sample time, rebuild the history as tokens[:k] for s and tokens[:k'] for s' by masking.
  - Size the slot table as buffer / (min steps per episode) + N, so a slot is never reused while a transition still
    points at it.
  - This keeps memory small and avoids storing the history per transition.
- **Exploration noise:**
  - Per-episode σ ~ U[0.05, 0.6], with temporally correlated noise (OU / AR(1), ρ = 0.85, stationary std σ):
    `eps ← ρ·eps + sqrt(1−ρ²)·N(0,1); a = clip(π(z) + σ·eps)`.
- **Task-difficulty curriculum** (`--door-curriculum 1.2 10000 50000`):
  - Door width shrinks linearly from 1.2 to 0.6 between env steps 10k and 50k.
  - The geometry is rebuilt in 0.02 steps; eval is always at the final width.
- **Eval:** deterministic actor, greedy rollouts on fixed eval sets every 5k steps (2k samples per condition), plus a
  full final eval.

## 6. How the car / rigid-body setup was made to work (in order of importance)
1. **Correlated exploration noise.**
   - With iid Gaussian noise the body jitters, pushes into walls and almost never passes a 0.6 door. A random
     policy's hit rate is about 0.5%, so Q stays at 0.
   - OU noise raised that to about 3% (17% at width 1.0).
   - Manipulation analogue: iid action noise on a delta-pose controller rarely completes an insertion. Use correlated
     noise or action chunks.
2. **Precision curriculum.**
   - Start with wide doors (easy success) and narrow them. Without it TD3 collapses into wall-pushing.
   - Analogue: start with loose insertion tolerance or large targets, and anneal to the real tolerance.
3. **Noise curriculum** (section 3).
4. **Observe t / T_att and use a per-attempt time limit in training too.** Timeouts are failed attempts with their
   own token.
5. **Physics details that kept learning sane:**
   - an exact rectangle-vs-segment test (separating-axis theorem) with 4 sub-steps per move, so there is no tunnelling;
   - on contact, stop at the last valid sub-step and zero the velocity (no sliding);
   - collisions are counted and reported (`crash_rate`), but not penalized.
6. **A scripted oracle controller** (line-following / pure pursuit, plus a reverse-and-retry unstick manoeuvre for the
   car). It checks that every goal is reachable within T_att, sets T_att (2× the controller's longest), and gives the
   oracle baseline.
   - Analogue: a motion-planner policy that reaches any of the N targets.
7. **Seeds stall.** About 20% of runs never learn to reach doors at all (one of 2 Markov car seeds, 4 of 21 point-mass
   runs). Report stalled runs separately, run ≥ 2–3 seeds, and look at per-seed timeout rates.

With sparse feedback, ICL is limited by control, not search. 42–45% of its failed attempts on noisy images are
timeouts, so success levels off at 0.85–0.88 after 10 attempts. The side-bit and unit-vector runs almost never time
out. More frequent training successes probably also trained better control.

## 7. What did NOT work (the two-image code task) — lessons
- **Task:** two images, 100 codes; the first door crossed enters digit 1 and the second enters digit 2.
- **Result:** nothing got past about 9% first try (oracle ≈ 1.7 attempts per code). Details are in
  `experiments/2026-11-25-locked-doors-rigid-body.md`.
- **The reward is too rare.** A 1/100 chance per attempt means TD3's Q stays flat.
- **Shaping that pays per attempt gets farmed.** A bonus for the correct first digit taught the agent to re-enter it
  every attempt (repeat rate 0.6–0.9). Paying it once per episode made the reward too sparse again.
- **Showing both images at once was a big part of the difficulty.** Learning to switch from image 1 to image 2 after
  the first press was much of the problem. Showing only the image of the current digit, plus warm-starting from the
  doors agent, gave 35–44% first try with zero training.
- **TD3 fine-tuning destroys a good warm start when Q is flat.** Freezing the actor and encoder for 20k steps didn't
  help: it collapsed as soon as the actor trained. Untested fixes:
  - a behaviour-cloning penalty toward the initial actor (as in TD3+BC);
  - potential-based shaping;
  - fewer candidate goals;
  - imitation for the motor skill, with RL only for target choice.
- **Takeaway for manipulation:** keep the number of goals per attempt small (about 10), make each attempt's success
  reachable by exploration, and get the motor skill from a curriculum or demos before asking RL to also learn the search.

## 8. Evaluation protocol and baselines
- **Metrics:**
  - `success_within[k]`, k = 1..K: the main plot;
  - `first_attempt_acc`;
  - `mean_attempts` (unsolved counts as K + 1);
  - `mean_return` (discounted, so it rewards speed);
  - `repeat_rate`: retrying a goal already ruled out;
  - `timeout_rate`, `crash_rate`;
  - `path_ratio`: steps / scripted-controller steps.
- **Baselines:**
  - Markov TD3 trained on clean images: the "naive RL" of the epistemic-POMDP paper (Ghosh et al.);
  - ICL trained on clean images;
  - Oracle = supervised classifier p(y|x̃) (trained on clean or noisy images, the better one reported per
    condition) + elimination with the same feedback + scripted controller.
- **Plots:**
  - seed means of success within k;
  - rows = dynamics, columns = clean vs noisy test cues;
  - ICL per feedback type, Markov in grey, oracle in pink.

## 9. Numbers to aim for (car dynamics, seed mean of 2, test set)
| agent | clean: first try / mean attempts | noisy: first try / mean attempts |
|---|---|---|
| ICL side bit | 0.85 / 1.20 | 0.72 / 1.41 |
| ICL unit vector | 0.74 / 1.27 | 0.63 / 1.39 |
| ICL sparse | 0.83 / 1.58 | 0.68 / 2.82 |
| Markov clean train (one of 2 seeds stalled) | 0.56 / 5.41 | 0.23 / 8.73 |
| oracle sparse / side / unit vector | 0.85 / 1.24 / 1.18 / 1.15 | 0.79 / 1.41 / 1.28 / 1.21 |

(The oracle row gives first try, then mean attempts for each feedback type.) Momentum dynamics is similar.

## 10. Suggested plan for the ManiSkill port
1. Pick a task with N ≈ 5–10 discrete targets and a visual cue. Examples:
   - place a cube in one of N bins;
   - insert a peg in one of N holes;
   - press one of N buttons;
   - the cue is an image or texture whose class maps to a target.
2. Write a scripted or motion-planner oracle first. It verifies reachability, sets T_att, and gives the oracle baseline.
3. Episode wrapper:
   - K attempts, reset the robot/object to the start between attempts, the same cue for the whole episode;
   - a per-attempt time limit observed as t / T_att;
   - success-only reward, then the attempt token.
   - GPU-parallel ManiSkill envs fit the N = 256 vectorized recipe directly.
4. Train with the section 5 recipe. Include OU noise and a precision curriculum from day one; don't wait for the
   collapse.
5. Train Markov and ICL and compare.
6. Hold out cue instances for test, add cue noise with a curriculum, and evaluate clean vs noisy on fixed sets.
7. Start with side-bit-like feedback (the easiest regime that still needs search), then sparse.

Existing ManiSkill pieces worth checking first (as of 2026-11-28):
- `PegInsertionSideBias-v1` (`docs/claude/implementations/peg-hidden-hole-env.md`) already has a hidden goal that
  stays fixed across attempts (a biased observed hole pose).
- `examples/baselines/ppo/icl_tasks.py` has hole-pose train/test `SPLITS` (the checker hold-out).
- `docs/claude/implementations/rl2-peg.md` describes the RL2/PPO peg code.
- The difference from this recipe: the hidden goal there is continuous (a pose offset). The doors result relies on a
  small discrete goal set that the cue gives a posterior over. A discretized version (N candidate hole poses, a cue
  picking one) would be the closest port.
- The old ICL student code was removed (last at commit `292cab0`).

## Source files (fashion repo)
- `doors_car.py`: rigid-body env, collisions, scripted controllers, Oracle, selftest.
- `train_car.py`: TD3 + ICL trainer, eval, oracle eval, warm start and code-task options.
- `doors.py`: `TFEnc`, `attempt_token`, feedback types, layouts.
- `fmnist.py`: `add_noise`, the DrQ `Encoder`, data loading.
- `fmnist_fixed.py`: `noisy_sets` (eval conditions).
- Docs:
  - `docs/claude/implementations/locked-doors-rigid-body.md`, `locked-doors-continuous.md`;
  - `docs/claude/experiments/2026-11-25-locked-doors-rigid-body.md`, `2026-11-25-locked-doors-continuous.md`;
  - `2026-11-24-KEY-transformer-icl-search.md` (the original discrete result).
- Videos: `video_car.py` → `logs/videos_car/`.
