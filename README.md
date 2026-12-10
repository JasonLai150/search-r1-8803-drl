# search-r1-8803-drl

A small-scale, self-written replication of **Search-R1** (Jin et al., COLM 2025,
[arXiv 2503.09516](https://arxiv.org/abs/2503.09516)): an LLM learns with
outcome-only RL when and what to search while it reasons.

This repo is the baseline: GRPO, exact-match reward, retrieved-token loss
masking. It does not use verl, vLLM or the authors' code.

**Results so far, and what is left to run: [RESULTS.md](RESULTS.md).**

| | Paper | Here |
| --- | --- | --- |
| Policy | Qwen2.5-3B / 7B | Qwen2.5-1.5B-Instruct, full fine-tuning |
| RL | PPO (default), GRPO | GRPO, G = 5, β = 0.001, clip 0.2, lr 1e-6 |
| Retriever | E5 over 2018 Wikipedia (21M passages) | BM25 over ~59k HotpotQA / 2Wiki context paragraphs, top-3 |
| Training data | NQ + HotpotQA | 4,800 HotpotQA questions |
| Evaluation | 7 QA sets, EM | 1,000 HotpotQA dev + 1,000 2Wiki dev, EM |
| Budget | 500 steps × 512, 8×H100 | 150 steps × (32 questions × 5 rollouts), 1×A100 |
| Search budget | 4 actions in total | up to 4 searches, then one answer-only turn |

## Where things are

```
searchr1/
  rollout.py    multi-turn generation with search; Trajectory.loss_mask is the paper's mask
  grpo.py       group advantages, clipped policy loss + KL on masked tokens, the update
  rewards.py    rewards: em (baseline), cost = EM·(1 − λ·n_search), flat = EM − λ·n_search
  retriever.py  BM25 search and passage formatting
  em.py         answer extraction and exact match (shared by training and evaluation)
  prompts.py    the paper's prompt template and the two baseline templates
  data.py       fixed question subsets and the shared corpus
  train.py      training CLI
  eval.py       evaluation CLI: no_search | rag | search_r1
  summary.py    seed aggregation and paired bootstrap over result files
configs/        baseline.yaml (A100), smoke.yaml (laptop)
scripts/        prefetch.py, build_corpus.py, plot_curves.py, summarize_results.py, pace_*.sbatch
runs/           per run: config.json, log.jsonl, sample rollouts (checkpoints are not committed)
results/        per-question evaluation results, training_curves.png
tests/          unit tests; no model download needed
docs/           design and implementation plan
```

**The loss mask.** A rollout is a list of token segments, each flagged as
written by the model or inserted by the environment (retrieved passages, the
rethink message). `Trajectory.loss_mask` in `rollout.py` turns those flags
into the mask; `selected_logprobs` in `grpo.py` is the only place it is
applied, for both the policy term and the KL term. `mask_retrieved=false`
turns it off for the ablation.

## Setup

Python 3.11.

```bash
python -m venv .venv && source .venv/bin/activate
# On a GPU cluster: first install the torch 2.15.0 build that matches the
# cluster's CUDA version (see the install selector on pytorch.org), then:
pip install -r requirements.txt
```

Download the model and build the data once, on a machine with internet (on a
cluster: a login node). Everything afterwards runs offline.

```bash
export HF_HOME=$PWD/hf_cache
python scripts/prefetch.py --model Qwen/Qwen2.5-1.5B-Instruct --data-dir data
```

This writes `data/train.jsonl` (4,800), `data/hotpot_dev.jsonl` (1,000),
`data/2wiki_dev.jsonl` (1,000) and `data/corpus.jsonl`. The subsets are fixed
by `--data-seed` (default 0) and do not depend on the training seed.

## Tests

```bash
python -m pytest tests -q
```

## Train

Run the 3-step shakedown first. It exercises bf16, checkpointing and memory
on the real GPU and saves a checkpoint; look at `gpu_mem_gb` in the log.

```bash
export HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1
python -m searchr1.train --config configs/baseline.yaml --max-steps 3 --out-dir runs/shakedown
```

A full run (about 150 steps):

```bash
python -m searchr1.train --config configs/baseline.yaml --seed 0 --out-dir runs/baseline_s0
```

On PACE-ICE the sbatch files are already set up (account `coc`, QOS
`coc-ice`). `scripts/pace_submit.sh` submits one run to several GPU types at
once (RTX PRO 6000 Blackwell, L40S, A40, A100 by default); the first copy to
start cancels the others.

```bash
# everything in one allocation: 3-step shakedown, automatic checks, and only
# if they pass the full run; then evaluation and the inference baselines
scripts/pace_submit.sh pipeline RUN=baseline SEED=0
# or the pieces on their own
scripts/pace_submit.sh train RUN=shakedown SEED=0 MAX_STEPS=3 TIME=00:45:00
scripts/pace_submit.sh train RUN=baseline SEED=0
```

The checks (`python -m searchr1.shakedown <run_dir>`) fail the pipeline if
the shakedown crashed, losses are not finite, the policy-gradient ratio does
not start at 1, fewer than 5% of rollouts end in an `<answer>` tag, or no
question had both a right and a wrong rollout.

Outputs go to `runs/<RUN>_s<SEED>/` and Slurm logs to `logs/`. Set `GPUS="a100"`
to restrict the GPU types, `EXTRA="key=value ..."` for config overrides, and
`MAIL_USER=you@example.com` to be emailed when the run ends or fails (the
spare copies are cancelled silently).

Any config value can be overridden as `key=value` after the options, for
example `lr=5e-6 token_budget=16384`.

Dynamic sampling trains only on questions where the rollouts disagree.
`sample_questions: 0` (the baseline) updates on every group. Set it to 48
to roll out 48 questions and keep the first 32 groups whose rewards are not
all equal. In `log.jsonl`, `em` and `searches` still cover every sampled
rollout, so they compare with a normal run at the same step; add `rollout_s`
and `update_s` to compare at the same wall time. `mixed_groups` is how many
sampled groups disagreed, and `trained_groups` is how many entered the update.

```bash
scripts/pace_submit.sh pipeline RUN=dynamic SEED=0 BASELINES=0 "EXTRA=sample_questions=48 ckpt_every=150"
```

Each run directory holds:

- `config.json`: the resolved configuration.
- `log.jsonl`: one line per step. `reward`, `searches`, `answered_rate`,
  `model_tokens` describe every sampled rollout; `mixed_groups` and
  `trained_groups` say how many of those groups disagreed and how many
  entered the update; `loss`, `kl`, `clip_frac`, `grad_norm` describe the
  update; `ratio_dev_first` should stay near 0 (the policy-gradient ratio
  before the first update of a step).
- `rollouts/step_XXXX.txt`: a few full rollouts with model and environment
  segments labelled.
- `ckpt/step_XXXX/`: weights only, bf16 (about 3 GB for 1.5B). There is no
  resume; a killed run is restarted.

Memory: full fine-tuning of the 1.5B model holds about 28 GB before any
batch is processed (fp32 weights, gradients, two AdamW moments, the bf16
reference copy). On top of that, `token_budget` is the padded size of one
training micro-batch and `gen_token_budget` the padded size (context plus
new tokens) of one `generate()` call. Both only change how the work is split
into batches. `log.jsonl` records `rollout_mem_gb` and `update_mem_gb` per
step, and the shakedown check warns above 85% of the card. If the pipeline's
shakedown runs out of memory it retries once with both budgets halved
(`LOW_MEMORY`) and keeps them for the full run.

If the first learning signs are missing (reward and `searches` flat), the
first knobs are `lr`, then the model size.

## Evaluate

Greedy decoding. Each call writes a JSON with a summary (EM, searches per
question, answered rate, overall and by question type) and one record per
question.

```bash
# inference baselines on the untrained model
python -m searchr1.eval --config configs/baseline.yaml --mode no_search --dataset hotpot_dev --out results/no_search_hotpot_dev.json
python -m searchr1.eval --config configs/baseline.yaml --mode rag       --dataset hotpot_dev --out results/rag_hotpot_dev.json
# a trained checkpoint
python -m searchr1.eval --config configs/baseline.yaml --mode search_r1 \
    --model runs/baseline_s0/ckpt/step_0150 --dataset hotpot_dev --out results/baseline_s0_hotpot_dev.json
```

`--dataset 2wiki_dev` gives the out-of-domain set; `scripts/pace_eval.sbatch`
runs both (`scripts/pace_submit.sh eval MODE=rag NAME=rag`). `--mode search_r1` without `--model` evaluates the untrained
model with the search prompt. An answer only counts if it is inside
`<answer>` tags, in every mode; check `answered_rate` before reading a low
EM as a wrong-answer problem.

## Summarize and plot

```bash
# tables: mean ± std over seeds, by question type, paired bootstrap against the baseline
python scripts/summarize_results.py
python scripts/plot_curves.py runs/baseline_s0/log.jsonl runs/baseline_s1/log.jsonl --out curves.png
# analysis for the report: answer format, break-even λ per question type, run
# agreement, training dynamics, search behaviour in the sample rollouts
python scripts/analyze.py --out results/analysis.md
```

`scripts/analyze.py` needs only the standard library and the files already in
`results/` and `runs/`; its output for the committed runs is in
[results/analysis.md](results/analysis.md).

## Laptop smoke test

`configs/smoke.yaml` runs two tiny steps with Qwen2.5-0.5B-Instruct on CPU
(about 2 minutes). It checks the pipeline, not learning.

```bash
python scripts/prefetch.py --model Qwen/Qwen2.5-0.5B-Instruct --data-dir data
python -m searchr1.train --config configs/smoke.yaml
```

## Known limitations

- Small model, few steps, one GPU: results are for comparing configurations
  under identical settings, not for matching the paper's numbers.
- The corpus is built from the context paragraphs of the questions we train
  and evaluate on, so every gold paragraph is present and retrieval is much
  easier than over open Wikipedia.
- BM25 instead of a dense retriever.
- Full fine-tuning at 1.5B on a single A100 has only been exercised here at
  0.5B on CPU; the shakedown run is the first test on real hardware.
