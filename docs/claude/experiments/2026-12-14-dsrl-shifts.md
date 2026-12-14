# DSRL clutter under test-time shifts (2026-12-14)

The final checkpoints of `2026-12-11-dsrl-clutter.md` (no-LoLip flow, 100M, 4 variants × seeds 0/1), evaluated under dynamics, actuation/sensing and cue-image shifts. User question: how do the variants hold up under different kinds of test-time shift?

## Setup
- **Code.**
  - `eval_dsrl_shifts.py`: the shift battery.
  - `plot_dsrl_shifts.py`: plotting.
  - Dynamics knobs are new kwargs of `PickClutterYCBSearch-v1`: `obj_mass_scale`, `obj_friction` (default material 0.3), `arm_stiffness_scale`, `arm_damping_scale` (PD defaults 1000 / 100).
- **Actuation/sensing shifts** are wrappers on `E.step` / `agent.mean`:
  - arm action gain;
  - Gaussian arm action noise (in normalised action units);
  - action latency (FIFO, zero arm delta for the first d steps);
  - Gaussian noise on the state observation fed to the flow and noise policy, in units of the flow's obs std.
- **Cue shifts:** the 16 single-factor splits of `objimg64_shift.npz` plus `test` and test_bg (background).
- **What the shifts can touch:** the policy's state input is privileged (proprio + object poses), so visual shifts only reach the cue image.
- **Eval.** Deterministic, K=4 forced, 2048 episodes per cell. Dynamics and actuation shifts are scored on val/clean cues (isolates the shift) and on test_bg/clean.
- **Runs.** Tillicum jobs 628997–629017 (one per run for env "none", one per dynamics shift). Results in `logs/runs/dsrl-shift-eval/*.json`.
- **Plots.** `logs/plots/dsrl_shifts_val.png`, `logs/plots/dsrl_shifts_test_bg.png`.

## Results (perf@1 → perf@4, mean of 2 seeds)
Cue-image shifts (clean images, training dynamics):

| split | π(w\|corrupt(s),h) | Markov π(w\|corrupt(s)) | π(w\|s,h) | Markov π(w\|s) |
|---|---|---|---|---|
| test (ID) | .96→.98 | .97→.98 | .97→.98 | .97→.98 |
| far | .66→**.93** | .52→.53 | .48→.50 | .58→.58 |
| dark | .72→**.88** | .65→.66 | .83→.85 | .69→.70 |
| occlude | .46→**.78** | .43→.43 | .40→.42 | .43→.43 |
| hue | .31→**.67** | .34→.34 | .41→.43 | .34→.33 |
| gray | .44→**.79** | .47→.47 | .42→.44 | .40→.41 |
| combo | .37→**.74** | .35→.35 | .28→.30 | .26→.26 |
| background (test_bg) | .78→**.94** | .78→.79 | .36→.39 | .41→.42 |

Dynamics and actuation shifts (val/clean cues):

| shift | π(w\|corrupt(s),h) | Markov π(w\|corrupt(s)) | π(w\|s,h) | Markov π(w\|s) |
|---|---|---|---|---|
| none | .97→.98 | .97→.98 | .97→.99 | .97→.98 |
| mass ×4 / ×8 | .95→.96 / .90→.91 | .95→.96 / .90→.91 | .92→.97 / .85→.91 | .93→.95 / .85→.87 |
| friction .05 / 1.0 | .96→.97 / .96→.98 | .95→.96 / .97→.96 | .94→.97 / .95→.97 | .95→.96 / .96→.97 |
| PD gain ×.25 / ×2 | .81→.81 / .96→.97 | .81→.81 / .97→.97 | .83→.84 / .95→.98 | .79→.78 / .96→.97 |
| damping ×.3 / ×3 | .16→.14 / .27→.27 | .17→.14 / .27→.27 | .18→.15 / .25→.30 | .16→.15 / .21→.22 |
| action gain .5 / .75 / 1.5 | .41→.43 / .86→.87 / .66→.67 | .40→.42 / .86→.87 / .68→.69 | .40→.50 / .81→.87 / .66→.67 | .38→.39 / .81→.83 / .67→.65 |
| action noise .2 / .5 | .80→.81 / .27→.28 | .80→.83 / .28→.29 | .78→.79 / .29→.29 | .78→.78 / .26→.25 |
| delay 1 / 2 / 4 | .90→.90 / .67→.62 / .18→.13 | .90→.88 / .64→.61 / .20→.14 | .89→.89 / .62→.62 / .19→.14 | .86→.87 / .59→.57 / .18→.14 |
| obs noise .1σ / .3σ | .90→.92 / .46→.47 | .90→.91 / .46→.50 | .89→.91 / .46→.47 | .89→.90 / .43→.48 |

On test_bg cues, π(w|corrupt(s),h) keeps most of its search gain under mild motor shifts:
- mass ×8: .71 → .86.
- action gain .75: .68 → .82.
- delay 1: .72 → .84.
- obs noise .1σ: .72 → .88.

The other variants stay flat.

## Takeaways
- **Cue shifts are where history-based search pays off.**
  - π(w|corrupt(s),h) recovers from the hardest cue shifts by searching: +.27 to +.37 on far, occlude, hue, gray and combo.
  - The Markov corrupt-cue control has the same attempt-1 success and stays flat.
  - None of these shifts was seen in training; only noise α was.
- **Dynamics and actuation shifts hurt every variant equally, and searching does not help.**
  - The frozen flow is shared, so attempt-1 success is the same across variants. The attempt 1 → 4 gain on val is ≈ 0 and timeouts dominate.
  - Feedback only says which object was lifted, so a motor failure looks like a timeout, and steering w can only pick a mode (object), not repair the motion.
- **Robust:** mass up to ×4, friction .05–1.0, PD gain ×.5–2 (stiffness and damping scaled together), small obs noise.
- **Brittle:**
  - changing the damping ratio (damping ×.3 or ×3 alone → .15–.3);
  - action gain ≠ 1;
  - action noise ≥ .2;
  - latency ≥ 2 steps;
  - obs noise ≥ .3σ.
- **Implication.** Search over the latent copes with *which-object* ambiguity, not with *how-to-move* shifts. Handling dynamics shifts would need a history-conditioned low level, or a latent space that also spans motor variations (e.g. a flow trained on demos under randomised dynamics) plus feedback that tells motor failure apart from a wrong target.
