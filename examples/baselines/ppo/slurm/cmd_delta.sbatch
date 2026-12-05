#!/bin/bash
# Run one arbitrary command on one NCSA Delta A40 (scripts/cluster/submit_cmd.sh with CLUSTER=delta).
# Cost: 0.5 GPU-hr per hour of the 200 GPU-hr bkeu-delta-gpu allocation (shared with UWLab); <=16 CPUs / 62G free.
# Env: CMD_B64 = base64 of the command, run from examples/baselines/ppo; output to logs/slurm/<job name>.log
#SBATCH --account=bkeu-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH --time=4:00:00
#SBATCH --output=/work/nvme/bkeu/whuey/ManiSkill/logs/slurm/%x-%j.out
export ROOT=/work/nvme/bkeu/whuey/ManiSkill
NAME=$SLURM_JOB_NAME
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
source /work/nvme/bkeu/whuey/venvs/maniskill/bin/activate
export OMP_NUM_THREADS=8
[ -n "$MS_VK_ICD" ] && export VK_ICD_FILENAMES=$MS_VK_ICD
[ -n "$MS_RENDER_BACKEND" ] && export MANISKILL_RENDER_BACKEND=$MS_RENDER_BACKEND
cd $ROOT/examples/baselines/ppo
CMD=$(echo "$CMD_B64" | base64 -d)
echo "+ $CMD"
bash -c "$CMD" > $ROOT/logs/slurm/$NAME.log 2>&1
echo "exit $?"
