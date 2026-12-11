# Results

Status as of Friday Dec 11, 2026. The final paper,
[CS_8803_DRL_Final_Paper.pdf](CS_8803_DRL_Final_Paper.pdf), reports seed 0 of the cost
reward only. This file includes both λ = 0.5 seeds.

**In one line:** the Search-R1 baseline trains and beats both inference baselines on two
seeds. The cost-aware reward at λ = 0.5 cuts searches in both of its seeds, but by very
different amounts: 32% and 17% on HotpotQA, 65% and 25% on 2Wiki. Its exact match is
within about 3 points of the baseline, which is less than the difference between the two
baseline seeds on 2Wiki, so we cannot say whether the saved searches cost any accuracy.
The baseline and λ = 0.5 have **two seeds** each; λ = 0.1 has **one**.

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
| **Cost reward, λ = 0.5** | 0, 1 | **0.324 ± 0.015** | **0.76 ± 0.11** | **0.238 ± 0.003** | **0.55 ± 0.28** |
| &nbsp;&nbsp;seed 0 | | 0.313 | 0.68 | 0.240 | 0.35 |
| &nbsp;&nbsp;seed 1 | | 0.334 | 0.84 | 0.236 | 0.75 |

The two-seed rows are the mean ± sample standard deviation over the seeds.

All trained runs: Qwen2.5-1.5B-Instruct, GRPO, 150 steps × 32 questions × 5 rollouts,
identical settings except the reward and the seed. Cost reward is `EM · (1 − λ · n_search)`.

Paired bootstrap of each run against each baseline seed (same questions, 95% interval).
A comparison is same-seed only when the run's seed matches the baseline's.

| Run | Dataset | EM difference, baseline seed 0 | EM difference, baseline seed 1 | Searches difference, baseline seed 0 |
|---|---|---|---|---|
| Baseline seed 1 | HotpotQA | +0.010 (−0.008 to +0.028) | n/a | +0.003 |
| Baseline seed 1 | 2Wiki | +0.037 (+0.015 to +0.060) | n/a | +0.002 |
| λ = 0.1, seed 0 | HotpotQA | −0.005 (−0.022 to +0.012) | −0.015 (−0.035 to +0.004) | +0.001 (0.000 to +0.003) |
| λ = 0.1, seed 0 | 2Wiki | +0.022 (+0.001 to +0.043) | −0.015 (−0.037 to +0.007) | −0.001 (−0.003 to 0.000) |
| λ = 0.5, seed 0 | HotpotQA | −0.010 (−0.031 to +0.011) | −0.020 (−0.043 to +0.002) | −0.315 (−0.343 to −0.286) |
| λ = 0.5, seed 0 | 2Wiki | +0.010 (−0.016 to +0.036) | −0.027 (−0.054 to −0.001) | −0.651 (−0.681 to −0.621) |
| λ = 0.5, seed 1 | HotpotQA | +0.011 (−0.010 to +0.033) | +0.001 (−0.020 to +0.022) | −0.164 (−0.187 to −0.141) |
| λ = 0.5, seed 1 | 2Wiki | +0.006 (−0.018 to +0.030) | −0.031 (−0.054 to −0.008) | −0.248 (−0.275 to −0.221) |

How to read this:

- **The cost reward cuts searches in both seeds, but how much depends on the seed.**
  Both baseline seeds search once per question, so the searches difference against
  baseline seed 1 is the same to within 0.003. Seed 0 of λ = 0.5 saves 0.32 searches per
  question on HotpotQA and 0.65 on 2Wiki; seed 1 saves 0.16 and 0.25. All four intervals
  are far from zero. The two λ = 0.5 seeds differ from each other by 0.15 searches per
  question on HotpotQA and 0.40 on 2Wiki, so "a third and two thirds" describes seed 0,
  not the method.
- **The EM differences are within seed noise.** The intervals resample questions only.
  Two baseline runs that differ only in the seed are 0.037 apart on 2Wiki, with an
  interval that excludes zero. Every cost-reward EM difference in the table is smaller
  than that.
- **On 2Wiki the sign depends on the baseline seed.** Both λ = 0.5 seeds are above
  baseline seed 0 (+0.010, +0.006) and below baseline seed 1 (−0.027, −0.031, both
  intervals excluding zero).
- **On HotpotQA the two λ = 0.5 seeds point in opposite directions.** Seed 0 is below
  both baseline seeds (−0.010, −0.020) and seed 1 is level with or above them (+0.011,
  +0.001). All four intervals include zero. Seed 1 is also the seed that kept more of
  its searches.
- **Averaged over seeds, λ = 0.5 costs no measurable EM.** Averaging each question
  over the two seeds of each configuration, the EM difference is −0.004 (−0.021 to
  +0.011) on HotpotQA and −0.011 (−0.029 to +0.007) on 2Wiki, and the searches
  difference is −0.241 (−0.265 to −0.217) and −0.451 (−0.475 to −0.426). These
  intervals also resample questions only, not seeds.
- **λ = 0.1 on 2Wiki is not a gain.** The +0.022 against seed 0 is inside the spread
  between baseline seeds.

## What the cost reward learned

In both seeds the λ = 0.5 model skips the search on comparison questions and keeps it on
bridge questions. This is the bridge-versus-comparison split the plan set out to look
for. How far the skipping extends beyond plain comparison questions differs by seed.

| Question type | n | Baseline EM, seed 0 | Baseline EM, seed 1 | λ = 0.5 EM, seed 0 | λ = 0.5 EM, seed 1 | λ = 0.5 searches / question, seed 0 | λ = 0.5 searches / question, seed 1 |
|---|---|---|---|---|---|---|---|
| HotpotQA bridge | 792 | 0.292 | 0.294 | 0.277 | 0.294 | 0.86 | 0.99 |
| HotpotQA comparison | 208 | 0.442 | 0.481 | 0.452 | 0.486 | 0.02 | 0.25 |
| 2Wiki bridge-comparison | 240 | 0.358 | 0.438 | 0.471 | 0.412 | 0.03 | 0.89 |
| 2Wiki comparison | 232 | 0.487 | 0.591 | 0.448 | 0.487 | 0.00 | 0.05 |
| 2Wiki compositional | 413 | 0.068 | 0.056 | 0.046 | 0.051 | 0.69 | 1.00 |
| 2Wiki inference | 115 | 0.026 | 0.017 | 0.035 | 0.026 | 0.51 | 1.00 |

Both baseline seeds search once on every type (1.00 to 1.01 searches per question).

- **Holds in both seeds:** comparison questions get few searches (HotpotQA 0.02 and
  0.25, 2Wiki 0.00 and 0.05) and HotpotQA bridge questions keep theirs (0.86 and 0.99).
- **Seed 0 only:** skipping the search on 2Wiki bridge-comparison questions (0.03
  against 0.89 for seed 1) and on a third to a half of 2Wiki compositional and inference
  questions (seed 1 searches on all of them). Seed 1 learned the narrower rule, and that
  is why its search reduction is about half of seed 0's.

The search counts by type are the result here. The EM columns by type are noisy: the
two baseline seeds differ by 0.08 on 2Wiki bridge-comparison and 0.10 on 2Wiki
comparison, so the λ = 0.5 seed 0 gain on bridge-comparison over baseline seed 0 should
not be claimed. Only HotpotQA bridge is stable across baseline seeds (0.292 and 0.294).
There λ = 0.5 seed 0, which skips 14% of the searches, is 0.015 to 0.017 lower, and
seed 1, which skips 1%, matches the baseline at 0.294. That is consistent with skipped
bridge searches costing EM, but it is two runs.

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

More detail (answer format, break-even λ, agreement between runs, example rollouts) is
in [results/analysis.md](results/analysis.md) for seed 0 and
[results/analysis_s1.md](results/analysis_s1.md) for seed 1. The seed-averaged tables
are in [results/summary.md](results/summary.md).

## Training curves

![Training curves](results/training_curves.png)

Trailing 10-step mean. Baseline seed 0 and λ = 0.1 settle at one search per rollout from
about step 65 to 70. Baseline seed 1 reaches the same train EM but stays slightly above
one search (1.01 to 1.05) and writes about twice as many tokens until step 140, because
it keeps writing a `<think>` step much longer (see Caveats). Neither λ = 0.5 run
settles. Seed 1 drops to about 0.4 searches per rollout around step 55, climbs back by
step 85, and, like baseline seed 1, keeps writing a thought, so it ends at about 68
tokens per rollout against 33 to 40 for the other runs.

## Status against the plan

**Done:**

- Baseline implemented from scratch (GRPO, EM reward, retrieved-token loss mask) and
  trained for the full 150 steps on PACE with two seeds. Both pass the plan's gate:
  reward and search rate both rise (train EM 0.07 → 0.46 and 0.06 → 0.44, search rate
  59% → 100% in both).
- No-search, naive RAG and untrained Search-R1 baselines evaluated on both dev sets.
- Cost-aware reward and flat-penalty reward implemented and unit-tested.
- Cost reward trained at λ = 0.1 (seed 0, no effect) and at λ = 0.5 (seeds 0 and 1, the
  result above).
- Seed aggregation and paired bootstrap script: `scripts/summarize_results.py`, output
  in `results/summary.md`.
- Per-seed analysis and example rollouts: `scripts/analyze.py`, `results/analysis.md`
  (seed 0) and `results/analysis_s1.md` (seed 1).
- Final paper: `CS_8803_DRL_Final_Paper.pdf` (cost reward seed 0 only).

**Not run:**

- A third seed of the baseline and of λ = 0.5, and a second seed of λ = 0.1. The plan
  asked for three seeds of each.
- The flat-penalty reward, the no-mask ablation and dynamic sampling
  (`sample_questions`). The code is in the repo and tested, but there are no results.
- The λ = 0.05 and 0.2 points of the sweep, and the G = 1 run.

## Caveats to keep in the write-up

- Seeds: two for the baseline and for λ = 0.5, one for λ = 0.1. The two baseline seeds
  differ by 1.0 EM point on HotpotQA and 3.7 on 2Wiki. On 2Wiki that is larger than any
  EM difference between a baseline seed and a cost-reward run (at most 3.1 points).
- The two λ = 0.5 seeds differ by 2.1 EM points on HotpotQA and 0.4 on 2Wiki, and by
  0.15 and 0.40 searches per question. The size of the search reduction is not pinned
  down by two seeds.
- Neither λ = 0.5 policy had settled: the search rate (10-step means) still moved
  between 0.65 and 0.87 (seed 0) and between 0.72 and 0.89 (seed 1) over the last 60
  steps.
- Train EM of the λ = 0.5 runs ends about 0.01 to 0.04 below the baselines' (0.43 and
  0.42 against 0.46 and 0.44, last 10 steps).
- The trained policies almost never search more than once (at most 3 of 1,000 dev
  questions in any run), so the cost reward can only show "search or skip", not
  "fewer hops".
- Written reasoning does not survive training in four of the five runs, judging by the
  sample rollouts saved every 10 steps. Baseline seed 0 and λ = 0.1 drop the `<think>`
  tag altogether by step 60 to 70. λ = 0.5 seed 0 ends with an empty `<think></think>`
  pair. Baseline seed 1 still writes a thought at step 130 and is down to bare tags
  around the search by step 140. λ = 0.5 seed 1 is the exception: it still writes a
  one-sentence thought (10 to about 50 words) in every sample rollout from step 40
  through step 150.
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
| `cost_l05_s1` | cost, λ = 0.5 | 1 | 48 GB slice, model not recorded | not recorded | 1.65 h | 37.4 GB |

Wall time includes the 6-minute shakedown and evaluation on both dev sets; for
`baseline_s0` it also includes the three untrained baselines. No run skipped an update.
`baseline_s1` was run on the code at commit `1e16fee` with `sample_questions` at its
default of 0, which trains on the same questions in the same order as before.
`cost_l05_s1` was run by Rustam; its saved configuration is identical to
`cost_l05_s0` except for the seed, and its log reports the same 47.4 GB of GPU memory as
the other runs. Its Slurm log is not in the repo, so the GPU model and wall time are not
recorded here.

## Files

- `results/*.json`: per-question predictions, EM and search counts for every system above.
- `runs/<run>/config.json`, `log.jsonl`, `rollouts/`: full configuration, per-step
  training metrics, and sample rollouts every 10 steps.
- Checkpoints are not in the repo (about 3 GB each).

Rebuild the tables and the figure:

```bash
python scripts/summarize_results.py --out results/summary.md
python scripts/analyze.py --seed 1 --out results/analysis_s1.md
python scripts/plot_curves.py "Baseline (EM reward), seed 0=runs/baseline_s0/log.jsonl" \
  "Baseline (EM reward), seed 1=runs/baseline_s1/log.jsonl" \
  "Cost reward, λ = 0.1, seed 0=runs/cost_s0/log.jsonl" \
  "Cost reward, λ = 0.5, seed 0=runs/cost_l05_s0/log.jsonl" \
  "Cost reward, λ = 0.5, seed 1=runs/cost_l05_s1/log.jsonl" --smooth 10 --out results/training_curves.png
```

`summarize_results.py` pairs each run with the baseline of the same seed, so it prints
the same-seed cells of the bootstrap table. The cross-seed cells, the seed 1 against
seed 0 rows and the seeds-averaged rows use `searchr1.summary.paired_bootstrap`
directly on the result files; the seeds-averaged rows average each question's EM and
search count over the two seeds before resampling.

Launch another run (see README, Train):

```bash
scripts/pace_submit.sh pipeline RUN=baseline SEED=2 BASELINES=0 "EXTRA=ckpt_every=150"
scripts/pace_submit.sh pipeline RUN=cost_l05 SEED=2 BASELINES=0 "EXTRA=reward=cost reward_lambda=0.5 ckpt_every=150"
```
