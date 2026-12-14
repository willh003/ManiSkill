#!/bin/bash
# Launch the DSRL-with-randomised-dynamics runs on Tillicum (dsrl_clutter.py --dyn train), 3 chained 8h jobs per run.
# Flow: local logs/runs/dsrl-flow-dyn-s<seed>/checkpoints/final.pt (copied to the cluster). Run dirs on stf, symlinked.
# Usage: scripts/cluster/launch_dsrl_dyn.sh <seed> [variants...]   (default: full tok trans markov)
#   full   pi(w | corrupt(s), motor tokens, transition window)
#   tok    pi(w | corrupt(s), motor tokens)          (across-attempt adaptation only)
#   trans  pi(w | corrupt(s), transition window)     (within-attempt only)
#   markov pi(w | corrupt(s))
set -e
export CLUSTER=tillicum
source "$(dirname "$0")/config.sh"
s=$1; shift
variants=${@:-full tok trans markov}
flow=dsrl-flow-dyn-s$s
STF=/gpfs/projects/stf/wph52/ManiSkill-runs
LOCAL=$(cd "$(dirname "$0")/../.." && pwd)
ssh "$REMOTE_HOST" "mkdir -p $STF/$flow/checkpoints && cd $REMOTE_DIR/logs/runs && { [ -e $flow ] || ln -s $STF/$flow $flow; }"
cat "$LOCAL/logs/runs/$flow/checkpoints/final.pt" | ssh "$REMOTE_HOST" "cat > $STF/$flow/checkpoints/final.pt"
for v in $variants; do
  case $v in
    full) fl="--hist --trans";;
    tok) fl="--hist";;
    trans) fl="--no-hist --trans";;
    markov) fl="--no-hist";;
  esac
  name=dsrl-dyn-$v-s$s
  ssh "$REMOTE_HOST" "mkdir -p $STF/$name && cd $REMOTE_DIR/logs/runs && { [ -e $name ] || ln -s $STF/$name $name; }"
  cmd="cd ../icl && python -u dsrl_clutter.py --seed $s $fl --dyn train --feedback motor --train_noise --flow \$ROOT/logs/runs/$flow/checkpoints/final.pt --name $name"
  j1=$(TIME=08:00:00 "$(dirname "$0")/submit_cmd.sh" "$name" "$cmd")
  j2=$(TIME=08:00:00 SBATCH_EXTRA="--dependency=afterany:$j1" "$(dirname "$0")/submit_cmd.sh" "$name" "$cmd")
  j3=$(TIME=08:00:00 SBATCH_EXTRA="--dependency=afterany:$j2" "$(dirname "$0")/submit_cmd.sh" "$name" "$cmd")
  echo "$name: $j1 -> $j2 -> $j3"
done
