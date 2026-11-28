# PegInsertionSideBias-v1 and the hole-pose task splits

Env: `mani_skill/envs/tasks/tabletop/peg_insertion_side_bias.py` (subclass of PegInsertionSide-v1, 100 steps). State obs = the clean 43-dim obs
(qpos 0:9, qvel 9:18, tcp pose 18:25, peg pose 25:32, peg half size 32:35, box_hole_pose 35:42, hole radius 42) + `hole_offset` (3) = 46.
Reset options keep a task fixed across its episodes:
- `offset` (n,3) = (dx, dy, dyaw) bias of the observed hole pose (default random, +-2 cm, +-0.1 rad; env vars `PEG_OBS_BIAS_XY/YAW`)
- `box_pose` (n,3) = true box (x, y, yaw) (default: PegInsertionSide-v1 random spawn; ranges `BOX_XY_LOW/HIGH`, `BOX_YAW_*`)
Helpers: `observed_hole_obs` (hole pose shifted by the offset), `peg_head_pos`. The hole is kinematic, so the final hole - peg head displacement
identifies the hidden pose exactly. The hole radius (obs 42) = peg radius + 3 mm (redundant). Geometry (peg/hole size) is fixed per env index
(reconfiguration_freq=0). Expert: `logs/runs/peg-expert-fast/final_ckpt.pt` (success_once ~0.73); strong expert `peg-expert-r1`.

## Task splits: `examples/baselines/ppo/icl_tasks.py`
`SPLITS` (checker, wide_ring, wide_half, wide_corner, wide_yaw, wide_all): box pose range (x, y, yaw) + train ("white") / test ("black") predicates
on the normalised pose in [0,1]^3. `checker_sample(n, region, device, gen, split)` rejection-samples box poses in region white | black | all.
Main split: wide_corner (box x +-0.15, y 0.1..0.5, train one corner, test the opposite). Used by `rl2_peg.py`, `meta_peg.py`, `ppo_tasks.py`,
`dagger_peg.py`, `scripts/plot_task_sets*.py`. The file name is historical: the ICL student code that used it was removed (see `docs/claude/README.md`).
