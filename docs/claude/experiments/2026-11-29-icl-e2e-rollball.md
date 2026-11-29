# End-to-end ICL on RollBallSearch: train on noisy vs. train on clean (sparse feedback)

Date: 2026-11-28/29. Code: `examples/baselines/icl/ppo_icl.py --arch flat` (commit 275b896), plotted with `plot_e2e.py`.
Plot: `logs/plots/icl_e2e_rollball.png` (+ `.json` summary). Runs and checkpoints: `logs/runs/icl-rollball-e2e-{markov,icl}-{noisy,clean}-s{0,1,2}/` (`checkpoints/final.pt`, `results.json`). Run on Tillicum, 1 MIG slice per run.

## Setup (all weights trained by PPO; nothing ever sees test cues)
- The task is RollBallSearch with N=5 discs and K=5 attempts. The cue is an FMNIST "tops" image (5 classes, mapped to discs by a fixed permutation). Feedback is sparse: the token is [hit one-hot | timeout].
- **Cue splits.**
  - Train: 5k images of FMNIST-train (randperm seed 0, first 5000).
  - Val: the next 2000 images of the same permutation, disjoint from train. Val is used for in-training evaluation and for all decisions.
  - Test: 5k images of FMNIST-test, used only in the final eval.
- **Architecture.** One flat network (`models.py`):
  - feat = CueEncoder(cue) (+ TFEnc(tokens), k/K for ICL);
  - belief = softmax(belief_head(feat)), with an auxiliary CE loss to the true target (`--aux_belief 1.0`, train cues only);
  - policy = Gaussian MLP(obs, belief, t/T_att, feat);
  - asymmetric critic.
  - Nothing is frozen.
- **Warm-start chain.**
  - Privileged goal policy (`icl-rollball-privileged-s0`, true target one-hot, no cue)
  - → e2e Markov (20M steps, lr 3e-4)
  - → e2e ICL from the Markov run with the same arm and seed (30M steps, lr 1e-4).
  - `--init_from` copies matching tensors and zero-pads the new input columns, so behaviour is unchanged at init.
- **Ablation: training cue noise.**
  - noisy: α ~ U(0, 1) per episode.
  - clean: `--no-train_noise`.
  - Both arms are evaluated on clean and noisy cues.
- lr 1e-4 for the ICL stage was chosen on val with a local debug run. With lr 3e-4 the motor degraded: timeouts rose from 0.13 to 0.25.

## Results (final eval, 2048 episodes per condition, mean over 3 seeds, success at attempt 1 → within 5)

| | test/clean | test/noisy | val/clean | val/noisy | train/clean | train/noisy |
|---|---|---|---|---|---|---|
| **ICL, noisy-trained** | 0.59 → **0.92** | 0.49 → **0.86** | 0.61 → 0.93 | 0.49 → 0.86 | 0.74 → 0.98 | 0.57 → 0.90 |
| ICL, clean-trained | 0.67 → 0.76 | 0.40 → 0.49 | 0.66 → 0.77 | 0.40 → 0.50 | 0.92 → 0.995 | 0.47 → 0.56 |
| Markov, noisy-trained | 0.46 → 0.80 | 0.40 → 0.71 | 0.47 → 0.81 | 0.39 → 0.71 | 0.53 → 0.88 | 0.43 → 0.74 |
| Markov, clean-trained | 0.62 → 0.77 | 0.37 → 0.50 | 0.61 → 0.77 | 0.37 → 0.50 | 0.82 → 0.99 | 0.45 → 0.58 |
| oracle (classifier + elimination, privileged motor) | 0.66 → 0.99 | 0.57 → 0.98 | – | – | 0.86 → 1.00 | 0.68 → 0.99 |

The spread across seeds is small: within 5 attempts varies by at most ±0.02 across the 3 seeds in every cell.
Repeat rate (fraction of retries that go back to an already-tried disc) on test/clean:
- ICL noisy-trained: 0.19–0.24.
- ICL clean-trained: 0.40–0.66.
- Markov clean-trained: about 0.6.

## Takeaways
- **End-to-end ICL works, but only when trained on noisy cues.**
  - The noisy-trained ICL agent lifts test success within 5 attempts:
    - test/clean: 0.80 → 0.92;
    - test/noisy: 0.71 → 0.86.
  - These gains are over the matching Markov agent, which was its own warm start, and the agent's repeat rate is low.
  - Val and test agree to within 0.01, so val is a faithful proxy.
- **Clean-trained ICL does not learn to search.**
  - It memorizes the 5k training cues: belief accuracy is 0.999 and it succeeds on the first attempt 0.92 of the time on train/clean.
  - Its training episodes therefore almost never contain a failed attempt, so the token pathway gets no learning signal.
  - On held-out cues it behaves like the clean-trained Markov agent: it repeats the same wrong disc, and held-out success within 5 stays at about 0.76.
  - Training noise is what makes failures, and hence search, part of the training distribution.
- **The cost of noisy training** is a lower first-attempt success on clean test cues: 0.59 for noisy-trained ICL vs. 0.67 for clean-trained ICL.
- **Remaining gap to the oracle** (0.99 within 5) comes from two things:
  - a repeat rate of about 0.2;
  - timeouts of about 0.13, where the motor misses even with the right belief.
- **Next ideas** (all train-only):
  - longer ICL training;
  - mixing clean and noisy α;
  - a small belief-entropy bonus or an untried-target bias in the belief head;
  - running the same recipe on Clutter and PushT.
