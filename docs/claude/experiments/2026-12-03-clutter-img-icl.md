# Image-conditioned clutter: recurrent ICL PPO (2026-12-03)

Setup and code: `implementations/icl-search-maniskill.md`, section "Image-conditioned clutter". Commit f3a8e6f.
Tracker experiment: `clutter-img-icl`.

## Question
Given a rendered image of the target object (the 5 PickClutterYCBSearch objects), does a memory-conditioned policy pick the right object and search with feedback when the image is ambiguous or shifted?
- Ambiguous: noise α per episode.
- Shifted: held-out top-down views and surfaces.
- The comparison is with a Markov image-conditioned policy.

## Runs (Tillicum, 20M steps each, 1024 envs, K=5 forced attempts)
- **Recipe.** The motor is frozen, copied from `icl-clutter-privileged-s0` (0.97). Reward is dense, critic warm-up is 10 iterations, and the noise ramp is α_max 0 → 1 over 5–30% of training.
- **Runs.**
  - `icl-clutter-img-markov-s{0,1,2}`: goal head on the image only.
  - `icl-clutter-img-icl-gru-s{0,1,2}`: image plus a GRU over sparse attempt tokens (with the success bit).
  - `icl-clutter-img-oracle`: supervised classifier (clean- and noise-trained) plus elimination.
- **Outputs.** Each run writes `logs/runs/<name>/results.json` (perf@k, pass@k, retain/recover per split × α) and `checkpoints/final.pt`.

## Results
(pending)
