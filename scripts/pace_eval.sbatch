#!/bin/bash
# Evaluate one model in one mode on both dev sets.
#
#   # inference baselines on the untrained model
#   sbatch --export=ALL,MODE=no_search,NAME=no_search scripts/pace_eval.sbatch
#   sbatch --export=ALL,MODE=rag,NAME=rag scripts/pace_eval.sbatch
#   # a trained checkpoint
#   sbatch --export=ALL,MODE=search_r1,MODEL=runs/baseline_s0/ckpt/step_0150,NAME=baseline_s0 scripts/pace_eval.sbatch
#
# Set up for PACE-ICE; see pace_train.sbatch.

#SBATCH --job-name=searchr1-eval
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Default GPU: RTX PRO 6000 Blackwell (96 GB). scripts/pace_submit.sh overrides
# partition and GPU type on the command line to try several types at once.
#SBATCH --partition=ice-bw-cpu
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out         # logs/ must exist before submitting

set -euo pipefail

# When the same run was submitted for several GPU types (pace_submit.sh),
# the first copy to start cancels the ones still waiting, and a copy that
# starts while an older one is already running steps aside.
if [ -n "${RACE:-}" ]; then
  # Silence the spare copies first, so only the copy that runs sends mail.
  for spare in $(squeue -h -u "$USER" --name "$SLURM_JOB_NAME" -t PENDING -o %i); do
    scontrol update JobId="$spare" MailType=NONE || true
  done
  scancel -u "$USER" --name "$SLURM_JOB_NAME" --state=PENDING || true
  oldest=$(squeue -h -u "$USER" --name "$SLURM_JOB_NAME" -t RUNNING -o %i | sort -n | head -1)
  if [ -n "$oldest" ] && [ "$oldest" != "$SLURM_JOB_ID" ]; then
    echo "job $oldest is already running this; exiting"; exit 0
  fi
fi

REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"
mkdir -p logs results
source .venv/bin/activate                       # EDIT

export HF_HOME=${HF_HOME:-$REPO/hf_cache}       # EDIT
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

MODE=${MODE:?set MODE=no_search|rag|search_r1}
NAME=${NAME:?set NAME, used in the output file names}
CONFIG=${CONFIG:-configs/baseline.yaml}
MODEL_ARGS=()
if [ -n "${MODEL:-}" ]; then MODEL_ARGS=(--model "$MODEL"); fi

for DATASET in hotpot_dev 2wiki_dev; do
  python -m searchr1.eval --config "$CONFIG" --mode "$MODE" --dataset "$DATASET" \
    "${MODEL_ARGS[@]}" --out "results/${NAME}_${MODE}_${DATASET}.json"
done
