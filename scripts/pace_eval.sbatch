#!/bin/bash
# Evaluate one model in one mode on both dev sets.
#
#   # inference baselines on the untrained model
#   sbatch --export=ALL,MODE=no_search,NAME=no_search scripts/pace_eval.sbatch
#   sbatch --export=ALL,MODE=rag,NAME=rag scripts/pace_eval.sbatch
#   # a trained checkpoint
#   sbatch --export=ALL,MODE=search_r1,MODEL=runs/baseline_s0/ckpt/step_0150,NAME=baseline_s0 scripts/pace_eval.sbatch
#
# Lines marked EDIT are placeholders (see pace_train.sbatch).

#SBATCH --job-name=searchr1-eval
#SBATCH --account=EDIT_ACCOUNT          # EDIT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1                    # EDIT
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"
mkdir -p logs results
source .venv/bin/activate                       # EDIT

export HF_HOME=${HF_HOME:-$REPO/hf_cache}       # EDIT
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

MODE=${MODE:?set MODE=no_search|rag|search_r1}
NAME=${NAME:?set NAME, used in the output file names}
CONFIG=${CONFIG:-configs/baseline.yaml}
MODEL_ARGS=()
if [ -n "${MODEL:-}" ]; then MODEL_ARGS=(--model "$MODEL"); fi

for DATASET in hotpot_dev 2wiki_dev; do
  python -m searchr1.eval --config "$CONFIG" --mode "$MODE" --dataset "$DATASET" \
    "${MODEL_ARGS[@]}" --out "results/${NAME}_${MODE}_${DATASET}.json"
done
