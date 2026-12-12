# DSRL on image-cue clutter (2026-12-11)

Tracker experiment: `dsrl-clutter`. Code: `implementations/icl-search-maniskill.md`, section "DSRL clutter".

## Question
The latent-intention result (a discrete z steering a cue-blind motor) suggests steering a low-level policy is the right structure for in-context search. DSRL does this without codes: pretrain a multimodal flow policy π(a|s) on oracle grasps of every object, then train only the noise policy π(w|·) with PPO. User spec, 3 variants:
1. **dsrl-hist-corrupt:** π(w | corrupt(s), h). Cue noise α~U(0,1) per meta-episode; history of attempt-feedback tokens.
2. **dsrl-hist:** π(w | s, h), clean cues. Expected ≈ Markov, since the state tells you everything.
3. **dsrl-markov:** π(w | s), clean cues.

Settings: K=4 forced attempts, deterministic perf@k eval (val / test / test_shift / test_bg × clean / noisy, α sweep on test and test_bg).

## Step 1: oracle demos (`collect_flow_demos_clutter.py`)
- **Oracle.** Index motor `clutter-idx-k1-g97-nobonus-s{s}`.
- **Episodes.** K=1 episodes with a uniform random target. Executed with mean + 0.5σ noise and labelled with the mean action. Only successes kept.
- **Size.** 40k episodes per seed:
  - s0: 944k steps, oracle success .969;
  - s1: 979k steps.
- **Shape.** Mean episode length is 24 steps. Labels are chunks of 4 actions.
- **Saturation.** 36% of action entries are at ±1.
- **Files.** `logs/data/flow_demos_clutter_s{s}.npz`, split 90/10 by episode.

## Step 2: flow pretraining (`train_flow_clutter.py`) — LoLip at weight 50 breaks the flow
- **Flow input.** Observation and t only: no cue, no index.
- **Model.** Residual MLP, 512 wide × 4 blocks. Rectified-flow CFM; sampling is 10 deterministic Euler steps from w.
- **Penalty.** The user's LoLip penalty (N=500, T=50).
- **Rollout eval.** K=1 episodes from 2048 envs, w ~ N(0,I) per chunk. Seed 0:

| flow | iters | lift rate | distinct objects per start state (of 5, 16 draws) | val CFM |
|---|---|---|---|---|
| LoLip ×50 (spec), clip 1 | 60k | .14–.21 (whole run) | 1.5–2.0 | .145 at 8k, then rises to .23; grad norm 100s |
| LoLip ×50, clip 100 | 20k | .17–.21 | 1.9–2.3 | .17 |
| LoLip ×5 | 20k | .62 | 3.6 | .096 |
| LoLip ×1 | 20k | .67 | 3.9 | .095 |
| no LoLip | 20k | .65 | 3.9 | .094 |
| **no LoLip** | **60k** | **.96** (uniform over objects) | **4.6** | .082 |

- **Weights 1 and 5 do not bind.** The LoLip violating fraction stays at ~23%, the same as with no penalty.
- **Weight 50 binds** (violation ~10–15%) but stops imitation. The flow would have to contract strongly onto the saturated, near-deterministic action modes, which is what LoLip forbids.

Steering diagnostic (`scratchpad diag_flow.py`, 1024 envs, random target):
- **Oracle steering:** per chunk, pick the best of 16 w's by distance to the index oracle's first action.
- **LoLip ×50 flow:** steered success .20, w=0 lift .13–.16.
- **No-LoLip 60k flow:** steered success **.88**.
  - Lift is .94 whether w is fresh per chunk, fixed per episode, or 0; random-target success is ≈ .2.
- **Conclusion:** the no-LoLip flow is steerable enough for DSRL, while LoLip ×50 caps it near .2.
- **Decision (user):** run the 3 variants on both flows.

Flow checkpoints:
- `logs/runs/dsrl-flow-clutter-s{0,1}`: LoLip ×50, 60k (spec).
- `logs/runs/dsrl-flow-nolip-clutter-s{0,1}`: 60k. s0 was renamed from `dsrl-flow-abl-nolip60k`.
- Ablations: `logs/runs/dsrl-flow-abl-*`.

## Step 3: DSRL PPO (`dsrl_clutter.py`)
- **Init.** The w-policy mean starts ≈0 and logstd 0, so it starts as the base flow. The resnet18 cue encoder comes from `clutter-img-sanity-resnet18-s{s}`.
- **Optimisation.** SMDP PPO over chunk decisions, 100M env steps, lr 1e-4.
- **Smoke test (local, LoLip flow, 128k steps).** It runs end to end; perf at init is ≈ .02–.04 (= lift/5).
- **Runs.** Tillicum, 3 chained 8h jobs each, via `scripts/cluster/launch_dsrl_clutter.sh`. Run dirs are in /gpfs/projects/stf/wph52/ManiSkill-runs.
  - s0 LoLip: `dsrl-hist-corrupt-s0` 617851→52→53, `dsrl-hist-s0` 617854→55→56, `dsrl-markov-s0` 617857→58→59.
  - s0 no-LoLip: `dsrl-nolip-hist-corrupt-s0` 617860→61→62, `dsrl-nolip-hist-s0` 617863→64→65, `dsrl-nolip-markov-s0` 617866→67→68.
  - s1 LoLip: `dsrl-hist-corrupt-s1` 617885→86→87, `dsrl-hist-s1` 617888→89→90, `dsrl-markov-s1` 617891→92→93.
  - s1 no-LoLip: `dsrl-nolip-hist-corrupt-s1` 617894→95→96, `dsrl-nolip-hist-s1` 617897→98→99, `dsrl-nolip-markov-s1` 617900→01→02.
- **Seed-1 flows.** They reproduce seed 0: LoLip ×50 lift .155 with 1.6 distinct objects per start state (val CFM .20); no LoLip lift .94 with 4.6 (val CFM .086).
- **Throughput.** About 5.2k sps on a MIG slice, so 100M takes ≈5.5h and fits in the first 8h job; the chained jobs exit immediately.
- **Perf at init.** perf1 is ≈.02 for the LoLip flow and ≈.19 for the no-LoLip flow (≈ lift/5).

## Results
### Interim, 10M steps (in-training eval, n=512, deterministic perf@1 → perf@4)

| run | val clean | val noisy | test_bg clean |
|---|---|---|---|
| no-LoLip hist-corrupt s0 | .55 → .74 | .46 → .70 | .42 → .65 |
| no-LoLip hist s0 | .83 → .92 | .46 → .51 | .31 → .34 |
| no-LoLip markov s0 / s1 | .90 → .92 / .88 → .91 | .44 → .45 / .45 → .46 | .30 → .29 / .49 → .50 |
| LoLip-50, all 6 runs | .03–.06 | .03–.06 | .03–.05 |

- **Variant 1 (corrupt cue + history) searches already.** On noisy and test_bg cues its perf rises by ~.24 from attempt 1 to attempt 4.
- **Variants 2 and 3 are near-flat.** History without corruption ≈ Markov, as the user expected.
- **The LoLip-50 runs are not learning** (base ceiling ≈ .2).
- **Throughput.** About 3.8k sps with 12 jobs sharing the MIG node, so 100M ≈ 7.3h. The chained resume job covers the final eval if the first 8h job runs out.

### Interim, ~55M steps (seed mean, perf@1 → perf@4)
Curves: `logs/plots/dsrl_clutter_curves.png` (`plot_dsrl_curves.py --root logs/dsrl_metrics`; metrics.jsonl synced into `logs/dsrl_metrics/`).
- **No-LoLip variant 1 is still rising.** val noisy ≈ .75 → .94, test_bg clean ≈ .69 → .91.
- **Variants 2 and 3 plateaued by ~15M.** val noisy ≈ .5 and test_bg ≈ .35–.45, flat across attempts.
- **LoLip-50:** markov and hist are slowly learning (≈ .35–.39 on train and val clean, still rising); hist-corrupt is stuck at ≈ .05.

### Added ablation: Markov + corrupt, π(w | corrupt(s)) (user request, 2026-12-11)
- `--no-hist --train_noise`, no-LoLip flow only (the LoLip-50 hist-corrupt run is stuck, so a LoLip version would be uninformative).
- Launched about 3.9h after the others; it shares node g024 with them. Launcher variant: `markov-corrupt`.
  - `dsrl-nolip-markov-corrupt-s0` 619271→72→73.
  - `dsrl-nolip-markov-corrupt-s1` 619274→75→76.
- In plots it is plum (#892B5D).
- **Question it answers:** does the variant-1 gain come from using the history, or only from training on corrupted cues (cue robustness)? Its perf@k should be flat across attempts; compare its perf@1 with variant 1's.

### LoLip-50 runs cancelled (user, 2026-12-11 ~16:30 PST)
- All 6 LoLip-50 DSRL runs (`dsrl-{hist-corrupt,hist,markov}-s{0,1}`) and their resume jobs were cancelled at ~55–60M steps. Their last.pt and metrics remain in the stf run dirs.
- The main plot is now `plot_dsrl_curves.py`: val/clean and test_bg/clean, perf@1 (dotted) vs perf@4 (solid), no-LoLip flow only.

## Final results (100M steps, no-LoLip flow, final eval n=2048 per split, deterministic, seed mean of s0/s1)
Plots: `logs/plots/dsrl_clutter.png` (`plot_dsrl_clutter.py`, perf@k vs k on val/test_bg clean+noisy), `logs/plots/dsrl_clutter_curves.png` (`plot_dsrl_curves.py`, val/test_bg clean over training) and `logs/plots/dsrl_clutter_alpha.png` (`plot_dsrl_alpha.py`, perf@1/perf@4 vs test-time α on test_bg and test). Checkpoints: `logs/runs/dsrl-nolip-{hist-corrupt,markov-corrupt,hist,markov}-s{0,1}/checkpoints/final.pt`.

perf@1 → perf@4:

| variant | val clean | test clean | test_shift clean | test_bg clean | val noisy | test_bg noisy |
|---|---|---|---|---|---|---|
| **π(w\|corrupt(s),h)** | .97→.98 | .97→.98 | .88→**.96** | .77→**.94** | .79→**.95** | .63→**.91** |
| Markov π(w\|corrupt(s)) (ablation) | .97→.98 | .98→.99 | .88→.88 | .77→.78 | .82→.83 | .65→.66 |
| π(w\|s,h) | .97→.98 | .97→.98 | .86→.89 | .36→.39 | .53→.55 | .27→.28 |
| Markov π(w\|s) | .98→.98 | .97→.98 | .82→.83 | .41→.42 | .55→.56 | .29→.30 |

test_bg α sweep, perf@1 → perf@4:

| variant | α=0 | .25 | .5 | .75 | .9 |
|---|---|---|---|---|---|
| π(w\|corrupt(s),h) | .77→.94 | .76→.95 | .73→.93 | .54→.92 | .30→.82 |
| Markov π(w\|corrupt(s)) | .78→.78 | .78→.78 | .74→.75 | .57→.58 | .30→.30 |
| π(w\|s,h) | .37→.39 | .33→.35 | .26→.28 | .22→.23 | .20→.22 |
| Markov π(w\|s) | .41→.42 | .37→.37 | .29→.30 | .23→.23 | .20→.21 |

**Takeaways**
- **Corruption and history do separate jobs.**
  - Training on corrupted cues gives robustness: attempt-1 success on test_bg clean rises from .4 to .77, whether or not the policy sees history (the two corrupt variants have the same perf@1).
  - History gives search, but only together with corruption: +.17 from attempt 1 to attempt 4 on test_bg clean, and +.52 at α=.9.
- **History without corruption is ignored.** π(w|s,h) ≈ Markov on every split, as the user predicted.
- **DSRL works for search.** With the no-LoLip flow, only the latent noise is steered, and the history-conditioned noise policy reaches .94 / .91 on test_bg clean / noisy by attempt 4 (oracle .98).
- **ASTEROID distillation was not needed:** recurrent PPO on the noise policy learned to use the history.
