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

- Gallery of every split with the policy's success: `plot_cue_shifts.py <results.json>` → `logs/runs/clutter-img-shift-eval-resnet18-s1/cue_shifts.png`.
- **The user chose the background swap as the standard harder test:** `test_bg` = bg_noise + bg_stripes (4000 images). It is in every final eval from commit fe4bcdf on, whenever `objimg64_shift.npz` exists.

## Aux-loss chain results (small CNN, `--probe_aux 1`, noise curriculum; Markov 60M → ICL 100M, K=5)
- ICL final test perf@k: clean ≈ .80 flat, noisy ≈ .63 flat (s0, s1; s2 timed out in its final eval). It does **not** search: perf@k does not rise with k.

## ICL with per-attempt noise reveal curriculum (`--attempt_noise`, commit fe4bcdf)
- **Request (user, 2026-12-04):** recurrent/ICL PPO, meta-episodes of K=4 attempts, success/failure feedback after each attempt, warm start from the Markov policy.
  - The token also has the lifted object (sparse feedback, as in fashion).
  - Curriculum: early on, the first attempts are high-noise and a later attempt is clean (fail, then succeed). This anneals so that by the end one noise level is shared by every attempt.
- **Implementation (`AttemptNoise`):** cue_k = (1−α_k)x0 + α_k·ε.
  - α_k = (1−λ)·base + λ·s_k, with base ~ U(0,1), s_k ~ U(.85,1) for k < r and 0 for k ≥ r, and r ~ U{1..K−1}.
  - λ = 1 until 10% of training, then linearly to 0 at 60% (`--reveal_anneal 0.1 0.6`).
- **Runs:** `clutter-img-icl-attnoise-resnet18-s{0,1}`, init_from `clutter-img-sanity-resnet18-s{s}/final.pt`, 100M, lr 1e-4.
  - Tillicum jobs 566980→566981 (s0) and 566982→566983 (s1); each second job is afterany, resuming from last.pt.
  - Periodic eval on val and test_bg.
- **Smoke test (local, tiny):** the warm start reproduces the Markov policy. At λ≈1 the train rollouts show perf1 .08 → perfK 1.0, as designed.
- **Cancelled at ~14M (2026-12-04), wrong curriculum direction.** The user wants the converse: clean attempts first, then noisy ones, so later attempts can only succeed by using the remembered outcome (forces use of the history state). State at cancel: λ ≈ .91, train perf1 ≈ .18, perfK ≈ .85–.90.

## ICL with clean-first curriculum (`--reveal_order clean_first`, now the default; commit 6372b6b)
- s_k = 0 for k < r and U(.85,1) for k ≥ r (r ~ U{1..K−1}); otherwise as above (λ = 1 → 0 over 10–60%, K=4, init_from the Markov resnet18, 100M).
- **Runs:** `clutter-img-icl-cleanfirst-resnet18-s{0,1}`, Tillicum jobs 567400→567401 (s0) and 567402→567403 (s1), periodic eval on val and test_bg.
- **Result (cancelled at 82M / 74M, user: "clearly isn't working"):** no history use. While λ≈1, train perf at the noisy last attempt stayed at chance (~.17) for 30M steps. At λ=0, perf@k is flat (eval val noisy s0 .64/.65/.66/.65, s1 .69/.70/.70/.69). The big gains (test_bg clean .25 → .65, val noisy .45 → .67 vs the warm start) come from noise-robust image features, not search; a noise-trained Markov run would be the right control.

## ICL warm start by on-policy asymmetric distillation (ASTEROID; `distill_clutter.py`, commit c90a7d1)
- **Student** π(a | obs, noisy cue, attempt history): ICL resnet18 agent, K=4, init_from the Markov resnet18 (history columns zero).
- **Teacher** π(a | obs, true target): the frozen Markov `index` policy (`clutter-img-sanity-index-s{s}`; test perf ≈ .88 / .83).
- Per meta-episode, one noise level α ~ U(0,1) is shared by all 4 attempts; feedback tokens as in ppo_clutter.
- The student acts (sampled actions, so states and history are on-policy). At every step, MSE(student mean, teacher mean). The critic is also fitted to the student's GAE returns, and the probe is detached.
- Logged: per-attempt imitation MSE (all cues and α > .7). If the history is used, it should fall on later attempts.
- Then PPO fine-tune: `ppo_clutter.py --agent icl --K 4 --init_from <distill>/final.pt`, 100M, with shared noise (α_max = 1 from the start).
- **Runs:**
  - s0: `clutter-img-distill-resnet18-s0` (30M, job 569043) → `clutter-img-distill-ppo-resnet18-s0` (jobs 569044 → 569045).
  - s1: jobs 569046 → 569047 → 569048.

- **Result:** the distill step does learn to use history (train high-noise MSE falls over attempts, e.g. s0 .065 → .032), but the PPO fine-tune goes back to flat perf@k (val noisy s0 .75/.74/.75/.75, s1 .73/.72/.72/.72; clean ~.90). Most failures are timeouts (no lift), so the motor is the bottleneck.

## Bayes-elimination oracle (`eval_elim_clutter.py`, commit see git log)
Classifier = the trained Markov (no-history) selector `clutter-select-newmotor-nohist-s{s}` (resnet18, CE on the true index from the noisy cue -> p(target | cue)); at each attempt pick argmax over objects not ruled out by feedback (lifted on a failed attempt); after a success keep the lifted object; no-lift rules nothing out. Executed by the same .98 index motor. Runs `clutter-elim-oracle-s{0,1}` (local, 2048 eps per split).
- test_bg clean (seed mean): .68/.79/.87/.94 vs ICL selector .70/.84/.91/.94, Markov selector .68 flat, true index .98.
- val/test noisy: s0 .83/.89/.93/.96, s1 .85/.89/.94/.97 (ICL selector ≈ .86→.97).
- The ICL selector beats elimination with the Markov classifier's order at attempts 2–3 on test_bg, i.e. its learned search order is better than this classifier's posterior ranking under background shift (the classifier is not calibrated there; "Bayes-optimal" only relative to this classifier).
- Plot: logs/runs/clutter-select-newmotor-s0/perf_k_test_bg_clean_selectors_bayes.png.

## Distillation v2: strong teacher + expert-executed attempts (`distill_clutter.py --expert_p`, commit 8ba38b6)
Changes vs v1:
- Teacher is the retrained .98 index motor `clutter-idx-k1-g97-nobonus-s{s}` (v1 used the .86 one).
- Expert mixing: at each meta-episode start, each attempt is independently given to the teacher with probability p. The teacher executes its mean action. Its states are stored with the student's inputs (noisy cue + history) and teacher labels, so histories contain early successes and the student learns to read them.
  - p = .5, decaying linearly to 0 over the first 2/3 of 30M, so the last 10M are pure student.
- The critic is fit only on student-executed steps (copied into PPO via init_from).
- Logs `train_student_perf{k}` (attempts the student executed) besides `train_perf{k}`.
- Runs: `clutter-img-distill-mix-r18-s{0,1}` (Tillicum 584992 / 584995 crashed at 1M and 7M because /gpfs/projects was full; run dirs and logs/slurm are now symlinks into /gpfs/scrubbed/wph52/; resumed as 585426 / 585432), then PPO `clutter-img-distill-mix-ppo-r18-s{0,1}` (100M, shared noise; 585427→585431, 585433→585434).
- Distill result (30M, final eval, deterministic, perf@k attempt 1→4):
  - s0: val clean .93→.98, val noisy .73→.77, test_bg clean .72→.76, test_bg noisy .59→.62; train rollouts (sampled, p=0) .70→.82.
  - s1: val clean .97→.97, val noisy .77→.78, test_bg clean .74→.75, test_bg noisy .60→.61; train rollouts .76→.85.
  - vs v1 at 30M (val noisy .61→.62, test_bg clean .57–.62→.62): about +.12 at every attempt; the eval gain over attempts is still small (≤.04), the gain in sampled train rollouts is large (~.1).
  - Final ckpts copied locally (logs/runs/clutter-img-distill-mix-r18-s{0,1}/checkpoints/final.pt). PPO: see below.
- Diagnosis (train images, α=.9, 256 eps): the distilled student mostly does not lift anything (no lift .73: MSE regression to the mean of the teacher's motions toward the 5 objects). The v1 distill→PPO policy commits on attempt 1 (no lift .30, biased to tennis ball / Rubik's) but after a wrong lift the next attempt is a no-lift 87% of the time (success flat .27): it stops trying. Hypothesis: the shaped return (potential penalises wrong grasp/lift; fail-end bonus Phi_end/(1-γ) pays for ending near the target) makes hedging better than committing under uncertainty.
- Fix being tested: PPO from distill v2 with `--no-fail_end_bonus --shaping 0.25`, runs `clutter-img-distill-mix-ppo-nfb-sh025-r18-s{0,1}` (Tillicum 588955→588956, 588957→588958; run dirs in /gpfs/scrubbed). Compare against the default-reward PPO above.
- PPO results (100M, deterministic eval, seed mean perf@k attempt 1→4; ckpts + results.json copied to logs/runs/):
  - default reward: test_bg clean .78→.82, val noisy .81→.85, test a0.9 .26→.41.
  - no fail-end bonus, shaping .25: test_bg clean .79→.83, val noisy .81→.85, test a0.9 .31→.44.
  - Both are about +.07 over distill v2 and beat the ICL selector at attempt 1 (.70), but are flat after attempt 2 (selector .94, Bayes-elimination oracle .94 at attempt 4). Plot: logs/plots/clutter_e2e_ppo_nfb_test_bg_clean.png.
  - α=.9 train contexts (256 eps, `viz_select_rollouts.py --policy ... --split train --alpha 0.9 --all_attempts`), success at attempts 1/2/3/4 and P(no lift on the next attempt | wrong lift):
    - default s0 .31/.46/.48/.50, .18; s1 .23/.37/.34/.34, .58.
    - nfb-sh025 s0 .28/.51/.54/.53, .37; s1 .32/.38/.37/.37, .66.
    - Index selector (64 eps): .42/.66/.86/.86, .05.
  - Conclusion: the reward change does not fix giving up. Both variants do one real retry (attempt 2) and then repeat attempt 2's outcome; give-up rate is seed-dependent (.18–.66) rather than reward-dependent. Removing the fail-end bonus and lowering shaping is not the cause/fix; the end-to-end policy does not learn multi-step elimination.

## Index motor retrain (Markov, `--cue_input index`, K=1, γ .97, λ .9, 60M; commit e68097e)
Copies the old ppo_icl privileged expert (.97). Runs `clutter-idx-k1-g97-{bonus,nobonus}-s{0,1}` (Tillicum 569788–91).
Final val clean/noisy perf: bonus s0 .967/.980, s1 .982/.982; nobonus s0 .973/.971, s1 .978/.990 (the old index motor was ≈.88). The fail-end bonus makes no difference; the nobonus motors are used below.

## Proof of concept: history-conditioned index selector + frozen index motor (`select_clutter.py`, commit 13d9938)
At each attempt start a selector (resnet18 cue encoder + TFEnc over attempt tokens) samples an index c on-policy. The frozen index motor then executes c. Training is CE on the true index; there is no warm start. Eval is argmax. K=4, 20M steps, noise α ~ U(0,1).
- **Old motor** (`clutter-select-oldmotor-s{0,1}`, 569800/1), seed means, perf@k:
  - val noisy .76/.81/.83/.84
  - test noisy .73/.78/.80/.82
  - test_bg clean .57/.69/.75/.78
  - test_bg noisy .62/.73/.78/.80
  - clean cues are flat at ~.85 = motor ceiling, since sel_acc is 1.0.
  - Selection accuracy at attempt k, test_bg clean: .67/.81/.88/.91.
  - **perf@k rises with k: the policy searches.**
  - Comparison with Markov RL (resnet18, 100M; K=4 eval-only runs `clutter-markov-r18-eval-k4-s{0,1}`): test_bg clean is flat at .26/.25/.26/.25.
    - Plot: `logs/runs/clutter-select-oldmotor-s0/perf_k_test_bg_clean.png` (`plot_perf_k.py`).
    - Oracle line = the old motor given the true index, ≈.855.
- **New motor** (`clutter-select-newmotor-s{0,1}`, 574175/6), seed means, perf@k:
  - test_bg clean .70/.84/.91/.94
  - test_bg noisy .72/.84/.91/.95
  - val noisy .86/.93/.96/.97
  - test noisy .85/.91/.94/.96
  - clean val/test ≈.98 flat
  - Oracle (new motor, true index) on test_bg: .98.
  - Plot: `logs/runs/clutter-select-newmotor-s0/perf_k_test_bg_clean.png`.
- **Controls** (test_bg clean perf@k):
  - Selector `--no-history` + new motor (`clutter-select-newmotor-nohist-s{0,1}`): flat .68/.68/.68/.68. It repeats its pick, so attempt 1 equals the full selector's (.70).
  - Markov RL resnet18 fine-tuned on noisy cues, α ~ U(0,1), 40M (`clutter-markov-r18-noisyft-s0`): flat .56/.54/.56/.55 (clean-trained: .21). Val clean .81, val noisy .64.
  - s1 crashed at 25M when /gpfs/projects filled up (torch.save); resumed as job 584464.
  - **Conclusion:** the selector's attempt-1 edge over clean Markov RL comes from noise training (Markov .21 → .56) plus the supervised pick and the better motor (.56 → .68). History adds the climb .68 → .94.
  - Plot: `logs/runs/clutter-select-newmotor-s0/perf_k_test_bg_clean_controls.png`.


## Knows-but-doesn't-act: counterfactual-history test (`cf_history_clutter.py`, commit 519298c)
- Motivation: the detached probe on the end-to-end PPO policies reads the target at .93 by attempt 4 on test_bg clean (selector .96), but success stays .79–.86.
- Test: uninformative cue (alpha=1, pure noise), fabricated history at the start of one attempt, 1024 envs, deterministic. Conditions: succ1 (attempt 1 lifted X, success), fail1 (lifted X, failed), fail3 (three failed lifts; 2 objects remain). Output: logs/runs/cf-history/*.json; full log in this section's numbers.
- Results (lift a consistent object / lift a ruled-out object / no lift; probe argmax consistent):
  - Selector + index motor: succ1 .98/.00/.02; fail1 .98/.00/.02; fail3 .94/.03/.02 (pick consistent .97).
  - End-to-end PPO (4 runs, ranges): succ1 .13–.20 / .33–.67 / .13–.54 (probe .64–.95); fail1 .21–.43 / ~0 / .57–.78; fail3 .10–.24 / .05–.12 / .70–.81 (probe .58–.92).
  - Distill v2 (before PPO) s0: mostly no lift (.75–.82) in every condition.
- Conclusion: the end-to-end policies' features usually encode the belief implied by the history, but the motor does not act on it: told "X succeeded" they lift X only 13–20% of the time, and after three failures they mostly do nothing. Confirms the belief-to-action gap; not a reward problem.

## Belief bottleneck end to end (`ppo_clutter.py --agent pick`, commit 2735b0b)
- Architecture: pick head (resnet18 cue + TFEnc history + k/K, = the probe MLP) -> logits; at each attempt start c ~ softmax (eval: argmax), held for the attempt; motor = index-motor architecture on onehot(c) + p - sg(p) (straight-through, so PPO gradients reach the head and encoders); head also trained by CE on the true target (probe_aux 1, non-detached).
- Init: encoders / TFEnc / head (probe) / critic from distill v2 `clutter-img-distill-mix-r18-s{s}`; motor + logstd from index motor `clutter-idx-k1-g97-nobonus-s{s}`. Default reward, 100M, same args as `clutter-img-distill-mix-ppo-r18-s{s}`.
- Local smoke (64k steps): val clean .98, val noisy .77→.83.
- Runs: `clutter-img-pick-distill-mix-r18-s{0,1}` (Tillicum 600660→600661, 600662→600663; run dirs in /gpfs/scrubbed).
  - Both crashed at ~29M (2026-12-09 ~04:00: /gpfs full, checkpoint / tensorboard write failed); resumed from last.pt (iter 546) as 602457→602458, 602459→602460.
  - In-training eval at 25M (n=512, deterministic), seed 0 / seed 1, attempt 1→4: test_bg clean .78/.92/.96/.96 and .72/.91/.96/.96; val noisy .85→.97 both; test_bg noisy .70→.94 both. Already above the no-bottleneck end-to-end PPO (.78→.82 at 100M) and the selector (.70→.94). Plot: logs/plots/clutter_pick_bottleneck_25M_test_bg_clean.png.

## End to end without index supervision: learned discrete intention + intent noise (commit 12ee40b)
Goal (user, 2026-12-09): make the end-to-end policy behave like the selector without any index / belief supervision. The selector's useful structure is commitment (one discrete choice held for the attempt), a bottleneck (cue + history reach the motor only through that choice) and per-attempt credit; none needs labels.
- `--agent latent` (ppo_clutter): pi_hi(z | resnet18 cue, TFEnc history, k/K) over 8 codes, drawn at each attempt start (eval argmax) and held; motor(obs, t, onehot(z)) sees neither cue nor history. PPO: motor as usual; z log-prob at attempt-start steps with attempt-level advantage G(lambda=1) - sum_z' pi(z') V(s0, z') (critic sees onehot(z)); entropy bonus .01. Skips the pi_hi update when a rollout has <8 attempt starts (envs start in sync -> NaN std otherwise).
- Multiple-choice distillation (`distill_clutter.py --agent latent`): relaxed winner-take-all MSE onto the privileged teacher's actions (closest code gets the MSE, + .02 x all codes), so codes specialise to distinct reaches instead of averaging; pi_hi trained by CE onto the code that best matched the teacher over the attempt so far (weighted by t/T_att). Only signal: the teacher's actions, as for the icl distillation; no index or belief target for the student. Same recipe otherwise as distill v2 (init clutter-img-sanity-resnet18-s{s} encoder; motor/critic from scratch; expert_p .5 -> 0 over 2/3 of 30M).
- `--intent_dim 8` (icl): eps ~ N(0, I) appended to the motor input, redrawn at each attempt start (also at eval), held for the attempt; zero-init columns from distill v2. Side bet: lets the policy commit per draw instead of averaging.
- Runs (Tillicum; dirs in /gpfs/scrubbed):
  - `clutter-img-latent-distill-r18-s{0,1}` (602559→602560, 602565→602566) then `clutter-img-latent-ppo-r18-s{0,1}` (602561→602562, 602567→602568; 100M, default reward).
  - `clutter-img-distill-mix-ppo-eps8-r18-s{0,1}` (602563→602564, 602569→602570; 100M from distill v2, default reward; compare to clutter-img-distill-mix-ppo-r18).
- Yardstick: perf@k on test_bg / val noisy, and the counterfactual-history test (succ1: lift X; fail3: lift a remaining object).

### 2026-12-10: bottleneck + ε final results, counterfactual test

Storage: /gpfs/scrubbed filled again (2026-12-09 ~18:00), killing pick s0/s1 (82M) and eps8 s1 (97M). Moved those run dirs, the latent-ppo dirs and logs/slurm to `/gpfs/projects/stf/wph52/` (500G user quota) and resumed. Latent PPO hit the 8h limit at 73M (sps ~1650); resumed with TIME=06:00:00.

Final deterministic perf@k (seed mean of s0/s1):

| run | test_bg clean | val noisy |
|---|---|---|
| pick bottleneck (`clutter-img-pick-distill-mix-r18-s*`) | .78/.92/.96/.97 | .86/.93/.97/.98 |
| ε intent noise (`clutter-img-distill-mix-ppo-eps8-r18-s*`) | .82/.84/.84/.84 | .82/.85/.85/.85 |

Counterfactual-history test, α=1 (consistent / ruled out / no lift); JSON in logs/runs/cf-history/:
- pick: succ1 .99/.00/.01, fail3 .96/.03/.00 (same as the selector).
- eps8: succ1 .13–.14/.44–.45/.41–.42, fail3 .18–.19/.09–.13/.69–.72. Same as plain end-to-end PPO: ε does not close the belief-to-action gap.

Checkpoints copied locally to logs/runs/<run>/checkpoints/final.pt (pick, eps8, latent-distill).

### 2026-12-10: latent-intention PPO, interim eval at 73.7M steps

Snapshot `last.pt` of `clutter-img-latent-ppo-r18-s{0,1}` copied to logs/runs/<run>/checkpoints/snap.pt; evaluated locally with `--final_only` (results under `clutter-img-latent-ppo-r18-s*-snap74M`) and cf_history_clutter (`latent-ppo-r18-s*-74M-a*.json`). No index/target supervision anywhere in this pipeline (teacher motor actions only).

Deterministic perf@k, seed mean:

| split | latent (74M) | pick bottleneck (final) | ε / plain e2e (final) |
|---|---|---|---|
| test_bg clean | .82/.92/.96/.97 | .78/.92/.96/.97 | .82/.84/.84/.84 |
| val noisy | .85/.92/.95/.98 | .86/.93/.97/.98 | .82/.85/.85/.85 |

Counterfactual test α=1 (consistent / ruled out / no lift): succ1 .94–.95/.04–.05/.00–.01; fail3 .86–.96/.03–.13/.01. Matches the selector/bottleneck. The latent code is not the same as the probe's argmax (lift_eq_probe .3–.6 on empty/fail1), but its choices are consistent with the history, which is what matters.

### 2026-12-10: latent-intention PPO, final (100M)

Final deterministic perf@k from the cluster `[final]` eval (results.json, copied locally with final.pt), seed mean:

| method | test_bg clean | val noisy |
|---|---|---|
| **latent intention PPO** | **.83/.93/.97/.98** | **.88/.93/.96/.98** |
| belief bottleneck (index-sup.) | .78/.92/.96/.97 | .86/.93/.97/.98 |
| index selector (index-sup.) | .70/.84/.91/.94 | .86/.93/.96/.97 |
| ε intent noise PPO | .82/.84/.84/.84 | .82/.85/.85/.85 |
| plain end-to-end PPO | .78/.82/.82/.82 | .81/.84/.85/.85 |
| Markov noisyft (1 seed) | .56 flat | .65 flat |
| Bayes elimination oracle (w.r.t. Markov classifier) | .68/.79/.87/.94 | .84/.89/.94/.96 |

Plots: logs/plots/clutter_latent_test_bg_clean.png, logs/plots/clutter_latent_val_noisy.png (examples/baselines/icl/plot_clutter_latent.py).

Counterfactual test on final.pt (s0 / s1), α=1, consistent / ruled out / success: succ1 .93/.07/.93 and .89/.11/.89; fail3 .99/.01/.50 and .91/.08/.45 (.50 is optimal with 2 objects left). α=0.9: succ1 .99, fail3 .96–.98 consistent. The belief-to-action gap of plain end-to-end PPO (succ1 consistent .13–.20) is gone.

Takeaway: a per-attempt discrete latent (8 codes, motor sees only the code) + multiple-choice distillation + attempt-level PG on the code reproduces selector-level search with no index/target labels. Caveat: the distillation teacher is the index-conditioned motor, so the teacher is privileged (shared by all end-to-end arms).
