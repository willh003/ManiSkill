#!/bin/bash
# Launch the DSRL clutter PPO runs on Tillicum (examples/baselines/icl/dsrl_clutter.py), 3 chained 8h jobs per run
# (each resumes from last.pt). Flows (local logs/runs/<flow>/checkpoints/final.pt) are copied to the cluster first.
# /gpfs/projects/weirdlab is full: run dirs live in /gpfs/projects/stf/wph52/ManiSkill-runs, symlinked into logs/runs.
# Usage: scripts/cluster/launch_dsrl_clutter.sh <flow tag: lolip|nolip> <seed> [variants...]  (default: hist-corrupt hist markov; also markov-corrupt, hist-swap<eps>)
set -e
export CLUSTER=tillicum
source "$(dirname "$0")/config.sh"
tag=$1; s=$2; shift 2
variants=${@:-hist-corrupt hist markov}
flow=$([ "$tag" = lolip ] && echo dsrl-flow-clutter-s$s || echo dsrl-flow-nolip-clutter-s$s)
STF=/gpfs/projects/stf/wph52/ManiSkill-runs
LOCAL=$(cd "$(dirname "$0")/../.." && pwd)
ssh "$REMOTE_HOST" "mkdir -p $STF/$flow/checkpoints && cd $REMOTE_DIR/logs/runs && { [ -e $flow ] || ln -s $STF/$flow $flow; }"
cat "$LOCAL/logs/runs/$flow/checkpoints/final.pt" | ssh "$REMOTE_HOST" "cat > $STF/$flow/checkpoints/final.pt"
for v in $variants; do
  case $v in
    hist-corrupt) fl="--hist --train_noise";;
    hist) fl="--hist --no-train_noise";;
    markov) fl="--no-hist --no-train_noise";;
    markov-corrupt) fl="--no-hist --train_noise";;
    hist-embnoise) fl="--hist --train_noise --corrupt emb";;   # noise the cue embedding instead of the image
    hist-swapnoise*) fl="--hist --train_noise --corrupt both --swap_eps ${v#hist-swapnoise}";;   # swap w.p. eps, then noise
    hist-swap*) fl="--hist --train_noise --corrupt swap --swap_eps ${v#hist-swap}";;   # e.g. hist-swap0.5
  esac
  name=dsrl-$([ "$tag" = lolip ] || echo "nolip-")$v-s$s
  ssh "$REMOTE_HOST" "mkdir -p $STF/$name && cd $REMOTE_DIR/logs/runs && { [ -e $name ] || ln -s $STF/$name $name; }"
  cmd="cd ../icl && python -u dsrl_clutter.py --seed $s $fl --flow \$ROOT/logs/runs/$flow/checkpoints/final.pt --name $name"
  j1=$(TIME=08:00:00 "$(dirname "$0")/submit_cmd.sh" "$name" "$cmd")
  j2=$(TIME=08:00:00 SBATCH_EXTRA="--dependency=afterany:$j1" "$(dirname "$0")/submit_cmd.sh" "$name" "$cmd")
  j3=$(TIME=08:00:00 SBATCH_EXTRA="--dependency=afterany:$j2" "$(dirname "$0")/submit_cmd.sh" "$name" "$cmd")
  echo "$name: $j1 -> $j2 -> $j3"
done
