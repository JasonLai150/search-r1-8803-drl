#!/bin/bash
# One training run on one GPU.
#
#   sbatch --export=ALL,SEED=0 scripts/pace_train.sbatch
#   sbatch --export=ALL,SEED=0,MAX_STEPS=3,RUN=shakedown scripts/pace_train.sbatch   # do this first
#
# Lines marked EDIT are placeholders: account, GPU request syntax and paths
# differ per cluster and per user. Check them against your cluster's docs.

#SBATCH --job-name=searchr1
#SBATCH --account=EDIT_ACCOUNT          # EDIT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1                    # EDIT: request an A100 the way your cluster expects
#SBATCH --time=04:00:00                 # a 150-step run is planned at ~2.5 h
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}                 # EDIT if you submit from elsewhere
cd "$REPO"
mkdir -p logs
source .venv/bin/activate                       # EDIT: or your conda env

# Model and datasets were cached by scripts/prefetch.py on a login node.
export HF_HOME=${HF_HOME:-$REPO/hf_cache}       # EDIT: put this on scratch if home is small
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

SEED=${SEED:-0}
CONFIG=${CONFIG:-configs/baseline.yaml}
RUN=${RUN:-baseline}
EXTRA=${EXTRA:-}                                # e.g. EXTRA="lr=5e-6 token_budget=16384"

ARGS=(--config "$CONFIG" --seed "$SEED" --out-dir "runs/${RUN}_s${SEED}")
if [ -n "${MAX_STEPS:-}" ]; then ARGS+=(--max-steps "$MAX_STEPS"); fi

nvidia-smi
python -m searchr1.train "${ARGS[@]}" $EXTRA
