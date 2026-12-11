# Results

Status as of Thursday Dec 10, 2026, 9 pm.

**In one line:** the Search-R1 baseline trains and beats both inference baselines on two
seeds, and the cost-aware reward at λ = 0.5 cuts searches by a third on HotpotQA and two
thirds on 2Wiki. Its exact match is within about 2 points of the baseline, which is also
the size of the difference between the two baseline seeds, so we cannot say whether the
saved searches cost any accuracy. The baseline has **two seeds**; every other trained
run has **one**.

## Headline numbers

1,000 dev questions per dataset, greedy decoding, exact match (EM).

| System | Seeds | HotpotQA EM | HotpotQA searches / question | 2Wiki EM | 2Wiki searches / question |
|---|---|---|---|---|---|
| Untrained, no search | n/a | 0.074 | 0 | 0.182 | 0 |
| Untrained, naive RAG (one fixed search) | n/a | 0.172 | 1 | 0.149 | 1 |
| Untrained, Search-R1 prompt | n/a | 0.058 | 0.94 | 0.019 | 1.40 |
| **Search-R1 baseline** (EM reward) | 0, 1 | **0.328 ± 0.007** | 1.00 | **0.248 ± 0.026** | 1.00 |
| &nbsp;&nbsp;seed 0 | | 0.323 | 1.00 | 0.230 | 1.00 |
| &nbsp;&nbsp;seed 1 | | 0.333 | 1.00 | 0.267 | 1.00 |
| Cost reward, λ = 0.1 | 0 | 0.318 | 1.00 | 0.252 | 1.00 |
| **Cost reward, λ = 0.5** | 0 | **0.313** | **0.68** | **0.240** | **0.35** |

The baseline row is the mean ± sample standard deviation over its two seeds.

All trained runs: Qwen2.5-1.5B-Instruct, GRPO, 150 steps × 32 questions × 5 rollouts,
identical settings except the reward and the seed. Cost reward is `EM · (1 − λ · n_search)`.

Paired bootstrap of each run against each baseline seed (same questions, 95% interval).
Only the seed 0 column is a same-seed comparison.

| Run | Dataset | EM difference, baseline seed 0 | EM difference, baseline seed 1 | Searches difference, baseline seed 0 |
|---|---|---|---|---|
| Baseline seed 1 | HotpotQA | +0.010 (−0.008 to +0.028) | n/a | +0.003 |
| Baseline seed 1 | 2Wiki | +0.037 (+0.015 to +0.060) | n/a | +0.002 |
| λ = 0.1 | HotpotQA | −0.005 (−0.022 to +0.012) | −0.015 (−0.035 to +0.004) | +0.001 (0.000 to +0.003) |
| λ = 0.1 | 2Wiki | +0.022 (+0.001 to +0.043) | −0.015 (−0.037 to +0.007) | −0.001 (−0.003 to 0.000) |
| λ = 0.5 | HotpotQA | −0.010 (−0.031 to +0.011) | −0.020 (−0.043 to +0.002) | −0.315 (−0.343 to −0.286) |
| λ = 0.5 | 2Wiki | +0.010 (−0.016 to +0.036) | −0.027 (−0.054 to −0.001) | −0.651 (−0.681 to −0.621) |

How to read this:

- **The search reduction is solid.** Both baseline seeds search once per question, so the
  searches difference against seed 1 is the same to within 0.003.
- **The EM differences are not.** The intervals resample questions only. Two baseline
  runs that differ only in the seed are 0.037 apart on 2Wiki, with an interval that
  excludes zero. Every cost-reward EM difference in the table is smaller than that, and
  the sign for 2Wiki flips depending on which baseline seed is used.
- **λ = 0.1 on 2Wiki is not a gain.** The +0.022 against seed 0 is inside the spread
  between baseline seeds.
- On HotpotQA the λ = 0.5 run is below both baseline seeds (by 0.010 and 0.020). Both
  intervals include zero, but only just for seed 1. A cost of up to about 2 EM points
  cannot be ruled out with one cost-reward seed.

## What the cost reward learned

At λ = 0.5 the model skips the search on comparison questions and keeps it on bridge
questions. This is the bridge-versus-comparison split the plan set out to look for.

| Question type | n | Baseline EM, seed 0 | Baseline EM, seed 1 | λ = 0.5 EM | λ = 0.5 searches / question |
|---|---|---|---|---|---|
| HotpotQA bridge | 792 | 0.292 | 0.294 | 0.277 | 0.86 |
| HotpotQA comparison | 208 | 0.442 | 0.481 | 0.452 | 0.02 |
| 2Wiki bridge-comparison | 240 | 0.358 | 0.438 | 0.471 | 0.03 |
| 2Wiki comparison | 232 | 0.487 | 0.591 | 0.448 | 0.00 |
| 2Wiki compositional | 413 | 0.068 | 0.056 | 0.046 | 0.69 |
| 2Wiki inference | 115 | 0.026 | 0.017 | 0.035 | 0.51 |

Both baseline seeds search once on every type (1.00 to 1.01 searches per question).

The search counts by type are the result here. The EM columns by type are noisy: the
two baseline seeds differ by 0.08 on 2Wiki bridge-comparison and 0.10 on 2Wiki
comparison, so the λ = 0.5 gain on bridge-comparison over seed 0 should not be claimed.
Only HotpotQA bridge is stable across baseline seeds (0.292 and 0.294), and there the
λ = 0.5 run is 0.015 to 0.017 lower.

**Why λ = 0.1 did nothing.** Two reasons, both visible in the data:

- A search is worth far more than 10% of the reward. On HotpotQA bridge questions EM is
  about 0.29 with a search and about 0.05 without, so skipping only pays above λ ≈ 0.8.
  On comparison questions it is 0.44 to 0.48 against roughly 0.38, a break-even between
  λ ≈ 0.13 and 0.21. λ = 0.5 sits between the two, and the learned behaviour splits
  along that line. (The no-search figures come from the untrained model on questions it
  answered, so the break-even values are rough.)
- Once every rollout in a group searches once, every reward is scaled by the same
  factor, and GRPO's group normalization cancels it. From about step 60 the λ = 0.1 run
  has the same update as the baseline.

More detail on seed 0 (answer format, break-even λ, agreement between runs, example
rollouts) is in [results/analysis.md](results/analysis.md).

## Training curves

![Training curves](results/training_curves.png)

Trailing 10-step mean. Baseline seed 0 and λ = 0.1 settle at one search per rollout from
about step 65 to 70. Baseline seed 1 reaches the same train EM but stays slightly above
one search (1.01 to 1.05) and writes about twice as many tokens until step 140, because
it keeps writing a `<think>` step much longer (see Caveats). The λ = 0.5 run never settles.

## Status against the plan

**Done:**

- Baseline implemented from scratch (GRPO, EM reward, retrieved-token loss mask) and
  trained for the full 150 steps on PACE with two seeds. Both pass the plan's gate:
  reward and search rate both rise (train EM 0.07 → 0.46 and 0.06 → 0.44, search rate
  59% → 100% in both).
- No-search, naive RAG and untrained Search-R1 baselines evaluated on both dev sets.
- Cost-aware reward and flat-penalty reward implemented and unit-tested.
- Cost reward trained at λ = 0.1 (no effect) and λ = 0.5 (the result above), seed 0.
- Seed aggregation and paired bootstrap script: `scripts/summarize_results.py`.
- Seed 0 analysis and example rollouts: `scripts/analyze.py`, `results/analysis.md`.

**Not run:**

- A third baseline seed, and seeds 1 and 2 of the cost reward. The plan asked for three
  seeds of each; we have two of the baseline and one of each cost run.
- The flat-penalty reward, the no-mask ablation and dynamic sampling
  (`sample_questions`). The code is in the repo and tested, but there are no results.
- The λ = 0.05 and 0.2 points of the sweep, and the G = 1 run.

## Caveats to keep in the write-up

- Seeds: two for the baseline, one for each cost-reward run. The two baseline seeds
  differ by 1.0 EM point on HotpotQA and 3.7 on 2Wiki. On 2Wiki that is larger than any
  EM difference between a baseline seed and a cost-reward run (at most 2.7 points).
- The λ = 0.5 policy had not settled: its search rate (10-step means) still moved
  between 0.65 and 0.87 over the last 60 steps.
- Train EM of the λ = 0.5 run ends about 0.03 below the baseline's.
- The trained policies almost never search more than once (at most 3 of 1,000 dev
  questions in any run), so the cost reward can only show "search or skip", not
  "fewer hops".
- Written reasoning does not survive training in any run, judging by the sample
  rollouts saved every 10 steps. Baseline seed 0 and λ = 0.1 drop the `<think>` tag
  altogether by step 60 to 70. The λ = 0.5 run ends with an empty `<think></think>`
  pair. Baseline seed 1 still writes a thought at step 130 and is down to bare tags
  around the search by step 140.
- The untrained baselines are held back by format: only 53–59% of their outputs contain
  an `<answer>` tag at all.
- BM25 runs over the context paragraphs of our own questions, so retrieval is much
  easier than in the paper.

## Runs

| Run | Reward | Seed | GPU | Wall time | Training time | Peak GPU memory |
|---|---|---|---|---|---|---|
| `baseline_s0` | EM | 0 | RTX PRO 6000 Blackwell, 48 GB slice | 2 h 10 min | 1.77 h | 36.9 GB |
| `baseline_s1` | EM | 1 | same | 2 h 8 min | 1.92 h | 37.7 GB |
| `cost_s0` | cost, λ = 0.1 | 0 | same | 1 h 57 min | 1.75 h | 38.2 GB |
| `cost_l05_s0` | cost, λ = 0.5 | 0 | same | 1 h 49 min | 1.61 h | 36.7 GB |

Wall time includes the 6-minute shakedown and evaluation on both dev sets; for
`baseline_s0` it also includes the three untrained baselines. No run skipped an update.
`baseline_s1` was run on the code at commit `1e16fee` with `sample_questions` at its
default of 0, which trains on the same questions in the same order as before.

## Files

- `results/*.json`: per-question predictions, EM and search counts for every system above.
- `runs/<run>/config.json`, `log.jsonl`, `rollouts/`: full configuration, per-step
  training metrics, and sample rollouts every 10 steps.
- Checkpoints are not in the repo (about 3 GB each).

Rebuild the tables and the figure:

```bash
python scripts/summarize_results.py
python scripts/plot_curves.py "Baseline (EM reward), seed 0=runs/baseline_s0/log.jsonl" \
  "Baseline (EM reward), seed 1=runs/baseline_s1/log.jsonl" \
  "Cost reward, λ = 0.1, seed 0=runs/cost_s0/log.jsonl" \
  "Cost reward, λ = 0.5, seed 0=runs/cost_l05_s0/log.jsonl" --smooth 10 --out results/training_curves.png
```

`summarize_results.py` pairs each run with the baseline of the same seed, so it prints
the seed 0 column of the bootstrap table; the seed 1 column and the seed 1 against
seed 0 rows use `searchr1.summary.paired_bootstrap` directly on the result files.

Launch another run (see README, Train):

```bash
scripts/pace_submit.sh pipeline RUN=baseline SEED=2 BASELINES=0 "EXTRA=ckpt_every=150"
scripts/pace_submit.sh pipeline RUN=cost_l05 SEED=1 BASELINES=0 "EXTRA=reward=cost reward_lambda=0.5 ckpt_every=150"
```
