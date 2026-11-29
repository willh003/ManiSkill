# ICL search: RollBall + PickClutterYCB (2026-11-28)

Setup and code: `docs/claude/implementations/icl-search-maniskill.md`.

- 5 targets; an FMNIST "tops" cue selects the target.
- Train cues are a 5k FMNIST-train subset; test cues are the 5k FMNIST test images.
- Noisy condition: α~U(0,1).
- K=5 attempts, with an exact restore after each failed attempt.
- All cue agents use a frozen privileged-expert motor (`--init_motor ... --freeze_motor`), 20M PPO steps, 3 seeds.
- Eval: 2048 episodes per condition.

Plot: `logs/plots/icl_search.png` (numbers in `logs/plots/icl_search.json`); uploaded to the tracking artifact.
Runs: `logs/runs/icl-{rollball,clutter}-*` (`results.json`, `checkpoints/final.pt`), trained on Tillicum.

## Experts (privileged, true goal)
- RollBall `icl-rollball-privileged-s0`: 0.97 success (40M steps).
- Clutter `icl-clutter-privileged-s0`: 0.97 success (40M steps).

## Results (seed means; success at k=1 → within k=5)
| task | condition | Markov clean-trained | Markov noise-trained | ICL sparse | ICL unitvec | oracle (best) |
|---|---|---|---|---|---|---|
| RollBall | train/clean | 0.79 → 0.93 | 0.70 → 0.83 | 0.67 → 0.99 | 0.67 → 1.00 | 0.86 → 1.00 |
| RollBall | test/clean | 0.66 → 0.79 | 0.63 → 0.76 | 0.64 → 0.99 | 0.64 → 0.99 | 0.66 → 1.00 |
| RollBall | test/noisy | 0.46 → 0.57 | 0.53 → 0.66 | 0.55 → 0.98 | 0.55 → 0.99 | 0.57 → 0.99 |
| Clutter | train/clean | 0.89 → 0.95 | 0.83 → 0.89 | 0.79 → 1.00 | 0.78 → 1.00 | 0.95 → 1.00 |
| Clutter | test/clean | 0.71 → 0.75 | 0.72 → 0.77 | 0.72 → 1.00 | 0.72 → 0.99 | 0.71 → 1.00 |
| Clutter | test/noisy | 0.48 → 0.50 | 0.61 → 0.65 | 0.62 → 0.99 | 0.61 → 0.99 | 0.62 → 1.00 |

## Takeaways
- **The expert degrades on test.** The clean-trained Markov expert drops at k=1 from 0.79 (train) to 0.66 (test) on
  RollBall, and from 0.89 to 0.71 on Clutter. With noise the drop is to 0.46 / 0.48.
- **The Markov expert does not use extra attempts.** Its curve is flat: it repeats the same wrong target (repeat rate
  about 0.6). The small rise comes only from motor stochasticity.
- **ICL recovers.** It reaches 0.98–1.00 within 5 attempts on every condition and matches the oracle. Its repeat rate is
  about 0.04.
- **ICL gives up some first-attempt accuracy on train** (k=1 0.67 vs the clean expert's 0.79). It does not memorize
  the training cues, so it has no train/test gap.
- **Unit-vector feedback adds little over sparse here.** The oracle shows unitvec could reach about 0.95 at k=2 on
  Clutter test/noisy, while ICL is at about 0.81, so ICL does not yet exploit the direction fully.
- **TD3** (RollBall, 1 seed each, 100k steps): success-only reward gives 0. Shaped: Markov 0.24, ICL sparse
  0.13→0.39 within 5. It is limited by the from-scratch motor; see the implementation doc.

## PushT
- The first expert, `icl-pusht-privileged-s0` (100M steps), reached only 0.5.
- `icl-pusht-privileged-long-s1` (2048 envs, precision ramp) is at about 0.92 train success at 80M steps.
- The PushT sweep (same configuration) launches automatically from its post-ramp checkpoint (`checkpoints/expert.pt`).
  Results will go in a follow-up doc.
