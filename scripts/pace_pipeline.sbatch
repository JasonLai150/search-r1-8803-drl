#!/bin/bash
# One allocation, everything in order:
#   1. 3-step shakedown on this GPU
#   2. automatic checks on the shakedown (python -m searchr1.shakedown)
#   3. if they pass: the full training run, then evaluation of its last checkpoint
#   4. inference baselines on the untrained model (run even if the checks fail)
#
#   scripts/pace_submit.sh pipeline RUN=baseline SEED=0
#   scripts/pace_submit.sh pipeline RUN=cost SEED=0 EXTRA="reward=cost" SHAKEDOWN=0 BASELINES=0
#
# SHAKEDOWN=0 skips steps 1-2 and BASELINES=0 skips step 4, for runs after
# the first one on a GPU type that is known to work.
#
# Exit status is non-zero if the checks failed or training did not finish.
# Set up for PACE-ICE; see pace_train.sbatch.

#SBATCH --job-name=searchr1-pipeline
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=ice-bw-cpu
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out         # logs/ must exist before submitting

set -uo pipefail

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
cd "$REPO" || exit 1
mkdir -p logs results
source .venv/bin/activate

export HF_HOME=${HF_HOME:-$REPO/hf_cache}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

SEED=${SEED:-0}
CONFIG=${CONFIG:-configs/baseline.yaml}
RUN=${RUN:-baseline}
EXTRA=${EXTRA:-}
OUT="runs/${RUN}_s${SEED}"
SHAKE="${OUT}_shakedown"
TAG="${RUN}_s${SEED}"

stamp() { echo; echo "=== $(date '+%F %T') $*"; }
evaluate() {  # evaluate MODE NAME [--model PATH]
  local mode=$1 name=$2; shift 2
  for dataset in hotpot_dev 2wiki_dev; do
    python -m searchr1.eval --config "$CONFIG" --mode "$mode" --dataset "$dataset" "$@" \
      --out "results/${name}_${mode}_${dataset}.json" $EXTRA || echo "eval $name $mode $dataset failed"
  done
}

stamp "node $(hostname), job $SLURM_JOB_ID"
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" || exit 1

# A queue wait is expensive, so one out-of-memory failure gets a second try
# with smaller batches. These two settings change how the work is split into
# batches, not what is computed; the full run then uses them too.
LOW_MEMORY=${LOW_MEMORY:-"token_budget=4096 gen_token_budget=80000"}
shakedown() {  # shakedown [key=value ...]
  rm -rf "$SHAKE"
  python -m searchr1.train --config "$CONFIG" --seed "$SEED" --max-steps 3 --out-dir "$SHAKE" "$@" 2>&1 \
    | tee "logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.shakedown.txt"
}

if [ "${SHAKEDOWN:-1}" = 0 ]; then
  stamp "1/4 shakedown skipped (SHAKEDOWN=0)"
  train_status=0
else
  stamp "1/4 shakedown (3 steps)"
  shakedown $EXTRA
  train_status=$?
fi
if [ $train_status -ne 0 ] && grep -q "OutOfMemoryError" "logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.shakedown.txt"; then
  EXTRA="$EXTRA $LOW_MEMORY"
  stamp "1/4 out of GPU memory: retrying the shakedown with $LOW_MEMORY"
  shakedown $EXTRA
  train_status=$?
fi

stamp "2/4 checks"
status=1
if [ $train_status -eq 0 ] && { [ "${SHAKEDOWN:-1}" = 0 ] || python -m searchr1.shakedown "$SHAKE" --time-left "$(squeue -h -j "$SLURM_JOB_ID" -o %L)"; }; then
  rm -rf "$SHAKE/ckpt"  # the shakedown checkpoint has served its purpose
  stamp "3/4 training ($OUT)"
  if python -m searchr1.train --config "$CONFIG" --seed "$SEED" --out-dir "$OUT" $EXTRA; then
    status=0
  else
    echo "training did not finish; evaluating the last checkpoint that exists"
  fi
  last=$(ls -d "$OUT"/ckpt/step_* 2>/dev/null | sort | tail -1)
  if [ -n "$last" ]; then
    stamp "evaluating $last"
    evaluate search_r1 "$TAG" --model "$last"
  fi
else
  echo "checks failed (or the shakedown crashed): the full run was NOT started"
  echo "see $SHAKE/log.jsonl and $SHAKE/rollouts/"
fi

if [ "${BASELINES:-1}" = 0 ]; then
  stamp "4/4 inference baselines skipped (BASELINES=0)"
else
  stamp "4/4 inference baselines on the untrained model"
  evaluate no_search untrained
  evaluate rag untrained
  evaluate search_r1 untrained
fi

stamp "done, status $status"
exit $status
