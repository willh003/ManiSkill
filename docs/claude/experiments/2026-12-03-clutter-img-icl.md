# Image-conditioned clutter: end-to-end ICL PPO (2026-12-03)

Setup and code: `implementations/icl-search-maniskill.md`, section "Image-conditioned clutter". Tracker experiment: `clutter-img-icl`.

## Question
Given a rendered image of the target object (the 5 PickClutterYCBSearch objects), does a memory-conditioned end-to-end policy search with attempt feedback when the image is ambiguous (noise α) or shifted (held-out views and surfaces)? The comparison is with a Markov image-conditioned policy.

## First attempt (cancelled)
Runs `icl-clutter-img-{markov,icl-gru}-s*` and `icl-clutter-img-oracle`, at commit f3a8e6f.
- **Design.** A frozen privileged motor with a separate PPO goal head (the old `ppo_icl --arch goal` recipe).
- **Why cancelled.** It was stopped at about 6M steps: the user wants one end-to-end network, not motor and object choice split apart.
- **Partial results.** Training pass@5 was 0.94–0.97 for ICL vs 0.85 for Markov.

## Current runs: faithful port of the RollBallDyn hide-ball feedback pipeline (`ppo_clutter.py`, commit dfc9736)
- **Network.** One feed-forward network, all weights trained by PPO:
  - Markov: motor MLP on `[obs, t/T_att, CNN(cue)]`;
  - ICL: the same, plus `[TFEnc(attempt tokens), k/K]` appended.
- **No supervised signal reaches the policy.** The target probe is detached and trained by its own cross-entropy, like the `--no_u_slot` û probe.
- **Critic.** Asymmetric: true target, plus tokens.
- **Chain** (one Tillicum job per seed, `clutter-img-chain-s{0,1,2}`, jobs 559797–559799):
  1. `clutter-img-markov-s{s}`: from scratch, 60M steps, lr 3e-4. The noise α_max ramps 0 → 1 over 5–30% of training.
  2. `clutter-img-icl-s{s}`: `--init_from` the Markov run's final.pt (the new motor columns are zero, checked to give an identical action at init), 100M steps, lr 1e-4, critic warm-up 5, full noise from the start.
- **Episodes and reward.**
  - Token: `[lifted-object one-hot | timeout | success]`.
  - Every episode is forced to K=5 attempts.
  - Reward as in ppo_dyn: Φ each step, success pays 1/(1−γ), an unsuccessful end pays Φ_end/(1−γ). γ = 0.98.
- **Eval.** Deterministic mean action. Reports perf@k, pass@k, retain/recover and probe accuracy per attempt, on train, val, test and test_shift × α levels.
- **Reference.** `icl-clutter-privileged-s0`: given the true target, K=1, 0.97.

## Results
(pending)
