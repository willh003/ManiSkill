# Image-conditioned clutter: end-to-end ICL PPO (2026-12-03)

Setup and code: `implementations/icl-search-maniskill.md`, section "Image-conditioned clutter". Tracker experiment: `clutter-img-icl`.

## Question
Given a rendered image of the target object (the 5 PickClutterYCBSearch objects), does a memory-conditioned end-to-end policy search with attempt feedback when the image is ambiguous (noise α) or shifted (held-out views and surfaces)? The comparison is with a Markov image-conditioned policy.

## First attempt (cancelled)
Runs `icl-clutter-img-{markov,icl-gru}-s*` and `icl-clutter-img-oracle`, at commit f3a8e6f.
- **Design.** A frozen privileged motor with a separate PPO goal head (the old `ppo_icl --arch goal` recipe).
- **Why cancelled.** It was stopped at about 6M steps: the user wants one end-to-end network, not motor and object choice split apart.
- **Partial results.** Training pass@5 was 0.94–0.97 for ICL vs 0.85 for Markov.

## Second attempt (cancelled at 40M): faithful port with a detached probe (`ppo_clutter.py`, commit dfc9736)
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

- **Outcome.** Markov from scratch had 0 successes at 40M steps on all 3 seeds. Φ stayed at 0.09, the cue-blind level. Jobs 559797–559799 were cancelled and the ICL stage never ran.

### Diagnosis (local, 4–5M steps each; logs in `logs/diag/`, runs `diag-clutter-*`)
| variant | Φ at 3.5M | success by 5M |
|---|---|---|
| one-hot true target instead of CNN, K=1, γ .97 / λ .9 (the privileged setting) | 0.167 | 0.18 train, 0.38 val |
| one-hot true target, K=5, default hyperparameters | 0.146 | 0 (Φ still rising) |
| CNN cue, any of: joint / own optimizer group / frozen CNN / zero-init cue columns / clean or noisy images | 0.080–0.093 | 0 |
| cue zeroed (blind) | 0.078 | 0 |
| CNN cue + non-detached target CE aux loss, weight 1 (`--probe_aux 1`) | 0.113, still rising | — |

- The PPO-trained CNN features decode the target perfectly (detached probe accuracy 1.0), but the motor never uses them: the CNN policy performs at the blind level.
- PPO's credit signal alone does not teach the motor to read the image features within 40M steps, whereas a clean one-hot is picked up in about 3M.
- Gradient-clip domination is ruled out: CNN gradient norm ≈ 0.1 vs motor ≈ 1.
- Fix: an auxiliary target cross-entropy on the shared features (not detached). The network is still one end-to-end network, and this matches the original RollBall ICL recipe (aux MSE(û, u) weight 1 feeding the motor). It is not the hide-ball `--no_u_slot` recipe, which had a detached probe.

## Current runs: aux-loss chain (`--probe_aux 1`, commit d273b05)
- Same as the second attempt, except the target CE (weight 1) also trains the shared features: the CNN for Markov; CNN + TFEnc + k/K for ICL.
- Tillicum jobs 560310–560312 (`clutter-img-aux-chain-s{0,1,2}`): `clutter-img-aux-markov-s{s}` (60M) → `clutter-img-aux-icl-s{s}` (100M, init_from).
- A local 12M check runs alongside: `diag-clutter-aux1-noise12m`.

## Sanity ladder: what goal input does Markov PPO learn from? (Tillicum, 30M, clean cues, no aux; commits 6a00593, 1c16070)
`--agent markov --no-train_noise --cue_input X`, runs `clutter-img-sanity-{X}-s{0,1}`. Final deterministic perf@1, clean, mean of 2 seeds:

| cue_input | train | test | test_shift |
|---|---|---|---|
| index (one-hot true target) | .86 | .86 | .86 |
| index+image (small CNN) | .30 | .31 | .31 |
| resnet18 (ImageNet, fine-tuned, backbone lr ×0.1) | .20 | .19 | .15 |
| vae (frozen, `train_cue_vae.py`, z 32) | .12 | .11 | .03 |
| image (small CNN from scratch) | 0 | 0 | 0 |

- Pipeline is fine (index works); image features slow motor learning, even with the index present.
- resnet50 (fine-tuned) was too slow (760 sps on MIG, ~1.6k local); cancelled at ~6.7M by the user.
- **resnet18 continued to 100M** (resumed from last.pt; 30M results kept as `results_30M.json`, `final_30M.pt`). Train-time perf1 at 100M: s0 .69, s1 .81. s1 final: train .857, test .843, test_shift .719. (s0 final eval was re-run by a follow-up job after a timeout.)

## Harder cue test splits for the resnet18-s1 policy (`make_cue_shifts.py`, commit 1fb5810)
- `data/objimg/objimg64_shift.npz`: 18 single-factor splits × 2000 images (400/object) + `test`; contact sheet `objimg64_shift_sheet.png`. Factors are described in the script docstring.
- Eval: `ppo_clutter.py --final_only --init_from <final.pt> --final_cues objimg64_shift.npz` (Tillicum job 566722; run `clutter-img-shift-eval-resnet18-s1`). Deterministic, clean, K=5 forced. Chance ≈ .83/5 ≈ .17.

| split | perf@1 | probe acc |
|---|---|---|
| test (reference) | .83 | 1.00 |
| view_top | .84 | 1.00 |
| bright | .82 | .99 |
| roll90 / blur / lowres | .80 / .80 / .80 | .98 |
| near | .76 | .94 |
| roll180 | .75 | .95 |
| view_low | .74 | .91 |
| tint | .69 | .85 |
| distractor | .60 | .80 |
| dark | .57 | .85 |
| far | .39 | .56 |
| bg_stripes | .32 | .46 |
| bg_noise | .30 | .53 |
| occlude | .26 | .44 |
| hue | .24 | .38 |
| gray | .22 | .48 |
| combo (top + far + new surface + dark) | .09 | .26 |

- Robust to viewpoint, in-plane rotation, blur, low resolution and overexposure.
- Big drops: colour removed or changed (gray, hue → chance), background replaced, occlusion, small object (far). The policy relies largely on colour and on the plain-surface context.
- perf@k is flat over k for every split: the Markov policy cannot use failure feedback, so the hard splits are where an ICL policy could gain by searching.

## Results
(pending: aux chain)
