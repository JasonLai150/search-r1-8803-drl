#!/bin/bash
# One training run on one GPU.
#
#   sbatch --export=ALL,SEED=0 scripts/pace_train.sbatch
#   sbatch --export=ALL,SEED=0,MAX_STEPS=3,RUN=shakedown scripts/pace_train.sbatch   # do this first
#
# Set up for PACE-ICE (account coc, QOS coc-ice). Lines marked EDIT are the
# ones to change for another user or cluster.

#SBATCH --job-name=searchr1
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
#SBATCH --time=06:00:00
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

REPO=${REPO:-$SLURM_SUBMIT_DIR}                 # EDIT if you submit from elsewhere
cd "$REPO"
mkdir -p logs
source .venv/bin/activate                       # EDIT: or your conda env

# Model and datasets were cached by scripts/prefetch.py on a login node.
export HF_HOME=${HF_HOME:-$REPO/hf_cache}       # EDIT: put this on scratch if home is small
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

SEED=${SEED:-0}
CONFIG=${CONFIG:-configs/baseline.yaml}
RUN=${RUN:-baseline}
EXTRA=${EXTRA:-}                                # e.g. EXTRA="lr=5e-6 token_budget=16384"

ARGS=(--config "$CONFIG" --seed "$SEED" --out-dir "runs/${RUN}_s${SEED}")
if [ -n "${MAX_STEPS:-}" ]; then ARGS+=(--max-steps "$MAX_STEPS"); fi

nvidia-smi
python -m searchr1.train "${ARGS[@]}" $EXTRA
