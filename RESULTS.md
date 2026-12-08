# Results so far

Status as of Monday Dec 7, 2026, late evening. Results freeze Wednesday Dec 9 at noon.

**In one line:** the Search-R1 baseline trains and beats both inference baselines, and the
cost-aware reward at λ = 0.5 cuts searches by a third on HotpotQA and two thirds on 2Wiki
with no measurable loss in exact match. Every number below is from **one seed**.

## Headline numbers

1,000 dev questions per dataset, greedy decoding, exact match (EM).

| System | HotpotQA EM | HotpotQA searches / question | 2Wiki EM | 2Wiki searches / question |
|---|---|---|---|---|
| Untrained, no search | 0.074 | 0 | 0.182 | 0 |
| Untrained, naive RAG (one fixed search) | 0.172 | 1 | 0.149 | 1 |
| Untrained, Search-R1 prompt | 0.058 | 0.94 | 0.019 | 1.40 |
| **Search-R1 baseline** (EM reward) | **0.323** | 1.00 | **0.230** | 1.00 |
| Cost reward, λ = 0.1 | 0.318 | 1.00 | 0.252 | 1.00 |
| **Cost reward, λ = 0.5** | **0.313** | **0.68** | **0.240** | **0.35** |

All trained runs: Qwen2.5-1.5B-Instruct, GRPO, 150 steps × 32 questions × 5 rollouts,
seed 0, identical settings except the reward. Cost reward is `EM · (1 − λ · n_search)`.

Paired bootstrap against the baseline (same questions, 95% interval):

| Run | Dataset | EM difference | Searches difference |
|---|---|---|---|
| λ = 0.1 | HotpotQA | −0.005 (−0.022 to +0.012) | +0.001 (0.000 to +0.003) |
| λ = 0.1 | 2Wiki | +0.022 (+0.001 to +0.043) | −0.001 (−0.003 to 0.000) |
| λ = 0.5 | HotpotQA | −0.010 (−0.031 to +0.011) | −0.315 (−0.343 to −0.286) |
| λ = 0.5 | 2Wiki | +0.010 (−0.016 to +0.036) | −0.651 (−0.681 to −0.621) |

The intervals resample questions only. They do not cover run-to-run variation, which we
cannot measure until there is more than one seed.

## What the cost reward learned

At λ = 0.5 the model skips the search on comparison questions and keeps it on bridge
questions. This is the bridge-versus-comparison split the plan set out to look for.

| Question type | n | Baseline EM | λ = 0.5 EM | λ = 0.5 searches / question |
|---|---|---|---|---|
| HotpotQA bridge | 792 | 0.292 | 0.277 | 0.86 |
| HotpotQA comparison | 208 | 0.442 | 0.452 | 0.02 |
| 2Wiki bridge-comparison | 240 | 0.358 | 0.471 | 0.03 |
| 2Wiki comparison | 232 | 0.487 | 0.448 | 0.00 |
| 2Wiki compositional | 413 | 0.068 | 0.046 | 0.69 |
| 2Wiki inference | 115 | 0.026 | 0.035 | 0.51 |

The baseline searches exactly once on every type.

**Why λ = 0.1 did nothing.** Two reasons, both visible in the data:

- A search is worth far more than 10% of the reward. On HotpotQA bridge questions EM is
  about 0.29 with a search and about 0.05 without, so skipping only pays above λ ≈ 0.8.
  On comparison questions it is 0.44 against roughly 0.38, a break-even near λ ≈ 0.13.
  λ = 0.5 sits between the two, and the learned behaviour splits along that line.
  (The no-search figures come from the untrained model on questions it answered, so the
  break-even values are rough.)
- Once every rollout in a group searches once, every reward is scaled by the same
  factor, and GRPO's group normalization cancels it. From about step 60 the λ = 0.1 run
  has the same update as the baseline.

## Training curves

![Training curves](results/training_curves.png)

Trailing 10-step mean. The baseline and λ = 0.1 settle at one search per rollout from
about step 70. The λ = 0.5 run never does.

## Status against the plan

**P0, done:** the baseline works end to end and the modification has a first positive result.

- Baseline implemented from scratch (GRPO, EM reward, retrieved-token loss mask) and
  trained for the full 150 steps on PACE. It passes the plan's gate: reward and search
  rate both rise (train EM 0.07 → 0.46, search rate 59% → 100%).
- No-search, naive RAG and untrained Search-R1 baselines evaluated on both dev sets.
- Cost-aware reward and flat-penalty reward implemented and unit-tested.
- Cost reward trained at λ = 0.1 (no effect) and λ = 0.5 (the result above).
- Seed aggregation and paired bootstrap script: `scripts/summarize_results.py`.

**Not done:**

- More than one seed of anything. No mean ± std yet.
- Flat-penalty run and the no-mask ablation (code is ready, nothing has been run).
- Example rollouts from evaluation. Evaluation saves predictions but not the retrieved
  passages; training rollout samples are in `runs/*/rollouts/`.
- Report and video.

## Caveats to keep in the write-up

- One seed per configuration. The λ = 0.1 run behaves like a second baseline run, which
  gives a first hint of run-to-run spread: 0.5 EM points on HotpotQA, 2 on 2Wiki.
- The λ = 0.5 policy had not settled: its search rate (10-step means) still moved
  between 0.65 and 0.87 over the last 60 steps.
- Train EM of the λ = 0.5 run ends about 0.03 below the baseline's, although dev EM is level.
- The trained policies drop the `<think>` step and never search more than once, so the
  cost reward can only show "search or skip", not "fewer hops".
- The untrained baselines are held back by format: only 53–59% of their outputs contain
  an `<answer>` tag at all.
- BM25 runs over the context paragraphs of our own questions, so retrieval is much
  easier than in the paper.

## Suggested next steps

In priority order. Each run is about 1.9 hours on one 48 GB GPU.

1. **P1: seeds 1 and 2 for the baseline and for λ = 0.5** (4 runs, about 7.5 GPU-hours).
   This turns the headline comparison into mean ± std and is the only part that blocks
   the report. Launch by Tuesday morning to be safe for the freeze.
2. **P2: flat penalty `EM − 0.5 · n`, one seed** (1 run). The prediction is sharp at this
   λ: a searched bridge question is worth 0.29 − 0.5 < 0 on average, so the flat penalty
   should stop searching altogether, while the multiplicative form keeps searching on
   bridge questions. This tests the design argument directly.
3. **P2: baseline without the loss mask, one seed** (1 run). The paper's main ablation.
4. **P3: save retrieved passages during evaluation** and pull 2–3 example rollouts,
   including one "retrieved the answer, answered wrong".
5. **Drop:** the λ = 0.05 and 0.2 sweep (0.1 already has no effect) and the G = 1 run.
   The λ = 0.1 run stays in the report as the low end of the trade-off.
6. **Report and video:** the tables and figure above can go in as they are, labelled
   single-seed until item 1 lands.

## Runs

| Run | Reward | Seed | GPU | Wall time | Training time | Peak GPU memory |
|---|---|---|---|---|---|---|
| `baseline_s0` | EM | 0 | RTX PRO 6000 Blackwell, 48 GB slice | 2 h 10 min | 1.77 h | 36.9 GB |
| `cost_s0` | cost, λ = 0.1 | 0 | same | 1 h 57 min | 1.75 h | 38.2 GB |
| `cost_l05_s0` | cost, λ = 0.5 | 0 | same | 1 h 49 min | 1.61 h | 36.7 GB |

Wall time includes the 6-minute shakedown and evaluation on both dev sets; for
`baseline_s0` it also includes the three untrained baselines.

## Files

- `results/*.json`: per-question predictions, EM and search counts for every system above.
- `runs/<run>/config.json`, `log.jsonl`, `rollouts/`: full configuration, per-step
  training metrics, and sample rollouts every 10 steps.
- Checkpoints are not in the repo (about 3 GB each).

Rebuild the tables and the figure:

```bash
python scripts/summarize_results.py
python scripts/plot_curves.py "Baseline (EM reward)=runs/baseline_s0/log.jsonl" \
  "Cost reward, λ = 0.1=runs/cost_s0/log.jsonl" \
  "Cost reward, λ = 0.5=runs/cost_l05_s0/log.jsonl" --smooth 10 --out results/training_curves.png
```

Launch another run (see README, Train):

```bash
scripts/pace_submit.sh pipeline RUN=baseline SEED=1 BASELINES=0 "EXTRA=ckpt_every=150"
scripts/pace_submit.sh pipeline RUN=cost_l05 SEED=1 BASELINES=0 "EXTRA=reward=cost reward_lambda=0.5 ckpt_every=150"
```
