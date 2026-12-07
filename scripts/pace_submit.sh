#!/bin/bash
# Submit one run to several GPU types at once. Whichever copy starts first
# cancels the others, so the run takes the first GPU that frees up.
#
#   scripts/pace_submit.sh pipeline RUN=baseline SEED=0     # shakedown, checks, full run, evals
#   scripts/pace_submit.sh train RUN=shakedown SEED=0 MAX_STEPS=3 TIME=00:45:00
#   scripts/pace_submit.sh train RUN=baseline SEED=0
#   scripts/pace_submit.sh train RUN=baseline SEED=1 EXTRA="token_budget=16384"
#   scripts/pace_submit.sh eval MODE=rag NAME=rag
#   scripts/pace_submit.sh eval MODE=search_r1 NAME=baseline_s0 MODEL=runs/baseline_s0/ckpt/step_0150
#
# MAIL_USER=you@example.com emails you when a copy ends or fails. Every copy
# mails, so the copies cancelled by the winner each send a "cancelled" note.
#
# GPUS picks the types to try (default below: every type on PACE-ICE with at
# least 40 GB that had a queue estimate before the deadline).
set -euo pipefail

KIND=${1:?usage: pace_submit.sh train|pipeline|eval KEY=VALUE ...}; shift
for kv in "$@"; do export "$kv"; done
GPUS=${GPUS:-"rtx_pro_6000_blackwell l40s a40 a100"}

cd "$(dirname "$0")/.."
mkdir -p logs
case "$KIND" in
  train|pipeline) NAME_TAG="${RUN:-baseline}-s${SEED:-0}" ;;
  eval) NAME_TAG="${NAME:?set NAME}-${MODE:?set MODE}" ;;
  *) echo "unknown kind $KIND (train|pipeline|eval)"; exit 1 ;;
esac
JOB="sr1-$KIND-$NAME_TAG"
export RACE=1

for gpu in $GPUS; do
  case "$gpu" in
    rtx_pro_6000_blackwell) part=ice-bw-cpu ;;
    h100|h200) part=ice-gpu ;;
    *) part=coc-gpu,ice-gpu ;;
  esac
  sbatch --job-name "$JOB" --partition "$part" --gres "gpu:$gpu:1" ${TIME:+--time "$TIME"} \
    ${MAIL_USER:+--mail-type=END,FAIL --mail-user "$MAIL_USER"} \
    --export=ALL "scripts/pace_$KIND.sbatch"
done
squeue -u "$USER" --name "$JOB" -o "%.10i %.12P %.34j %.3t %.20S %b"
