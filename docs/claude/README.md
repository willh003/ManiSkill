# docs/claude

Notes kept by and for coding agents. Layout (see repo-root `CLAUDE.md`):

- `experiments/` one file per experiment: what was run, results, pointers to plots/checkpoints (in `logs/`)
- `implementations/` how the code works
- `info/` stable facts (cluster, logging, conventions; `remote-workflow.md` = how to sync/submit/pull from local)
- `ideas/` things to try
- `handoffs/` state-of-the-project notes for other agents
  - `handoffs/fashion-doors-icl-td3-2026-11-28.md`: how in-context search was made to work with TD3 in the fashion testbed (rigid-body/car locked doors: ICL design, train/test splits, exploration fixes, what failed), written for a manipulation port

Run outputs (runs, checkpoints, renders, Slurm logs) live in `logs/`, which is gitignored.

## Code cleanup (2026-10-27)
Experiment-specific scripts were removed (still in git history at commit 872e8b4 and earlier; experiment notes referring to them are historical):
the PushT noisy-observation distillation line (`distill_recurrent.py`, `ppo_noisy_obs.py`, `eval_obs_noise.py`, `eval_student.py`, plots, `distill_findings.md`),
PushT sanity/diagnostic scripts, expert video/drift, and the per-experiment plot scripts. Removed from `icl_episodic.py`: `iou`/`final_error_tcp`/`init_error_tcp`
feedback, `--hide-cube`, `--hide-grasp`, `--ctx-features`. Generic replacements: `plot_ppo_curves.py`.

## ICL code removal (2026-11-28)
All ICL (in-context learning transformer student) code was removed; the last commit with it is `292cab0` (`git show 292cab0:<path>`).
Removed: every `examples/baselines/ppo/icl_*.py` except `icl_tasks.py` (episodic DAgger student, checker hold-out, offline/paired BC vs ICL,
final-state correction, transformer ablations, on-policy loop, toy, clutter), `eval_icl_ablation.py`, `plot_icl.py`, `render_icl_language.py`,
`plot_checker_ft.py`, `slurm/icl*.sbatch`, `scripts/run_{icl_debug_*,bcfirst,c100b_local,c100g_local,c200_local,pose_dropout}.sh`,
`scripts/artifact_metrics.py`, `scripts/cluster/submit_{clutter,onpolicy,onpolicy_eval}.sh`, and the implementation docs
`icl-code-layout`, `icl-toy`, `pusht-goal-env-and-icl-student`, `clutter-cond-env-and-icl`, `checkerboard-holdout`
(`peg-hidden-hole-env-and-icl` became `peg-hidden-hole-env`). The ICL experiment / idea / handoff notes are kept as history; links in them
to removed code and docs refer to `292cab0`. `icl_tasks.py` now only holds the hole-pose `SPLITS` + `checker_sample` used by the RL2/PPO peg code.
The ICL-only envs (`PushTGoal-v1`, `PickCubeBias-v1`, `RotateDirHidden-v1`, `PickClutterYCBCond-v1`) and their expert sbatch files were kept.
