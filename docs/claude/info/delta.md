# NCSA Delta: running ManiSkill jobs (set up 2026-12-05)

Same local-driven workflow as Tillicum (`tillicum.md`), selected with `CLUSTER=delta`:
```
CLUSTER=delta scripts/cluster/push.sh
CLUSTER=delta TIME=10:00:00 scripts/cluster/submit_cmd.sh <job-name> "cd \$ROOT/examples/baselines/icl && python -u ..."
ssh delta 'squeue -u whuey'    # output: $ROOT/logs/slurm/<name>.log and <name>-<jobid>.out
```
- ssh alias `delta` (user whuey, password + NCSA Duo, ControlMaster). If it fails non-interactively, the user runs `! ssh delta`.
- **Allocation:** `bkeu-delta-gpu`, 200 GPU-hours total, **shared with the UWLab project** (`accounts` shows the balance).
  - A40 = 0.5 GPU-hr per hour, so a 10 h job costs 5. Check the cost before submitting many jobs.
  - Queue waits can be long (Priority).
- `cmd_delta.sbatch`: partition gpuA40x4, 1 GPU, 8 CPUs, 60G. The NVIDIA Vulkan driver works as is (no lavapipe needed). distill_clutter (resnet18, 1024 envs) runs at ~4.7k sps, about 2.5x a Tillicum MIG slice. The first job downloads the PhysX library to ~/.sapien (done). Optional env `MS_VK_ICD` / `MS_RENDER_BACKEND`, in case the Vulkan ICD needs overriding as on Tillicum.
- Repo `/work/nvme/bkeu/whuey/ManiSkill`.
  - venv `/work/nvme/bkeu/whuey/venvs/maniskill` (uv in `~/.local/bin`, py3.11, torch 2.6.0+cu124, sapien 3.0.3, the same package versions as Tillicum, editable mani_skill).
  - YCB assets in `~/.maniskill/data`; `data/objimg` was copied by hand.
- Checkpoints under `logs/` are never pushed; copy them, e.g.
  `ssh tillicum "cd /gpfs/projects/weirdlab/will/ManiSkill && tar cf - logs/runs/<run>/checkpoints/final.pt" | ssh delta "cd /work/nvme/bkeu/whuey/ManiSkill && tar xf -"`.
  Already there: `clutter-img-sanity-{index,resnet18}-s{0,1}/checkpoints/final.pt`.
