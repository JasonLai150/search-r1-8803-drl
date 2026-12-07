# Search-R1 small-scale baseline: design

Date: 2026-12-06 · Source plan: `Search-R1 Final Deliverable Plan (Team 37).md` · Paper: `search-r1.pdf`

## Intent

Team 37 needs a working small-scale replication of Search-R1 (GRPO, exact-match
reward, retrieved-token loss masking) that later serves as the reference for a
search-cost-aware reward. This design covers the baseline only: data and
retriever, evaluation with two inference baselines, and the training loop
(roles A and B in the plan). The first full baseline run must show rising
reward and rising search count (the plan's Sunday-night gate).

## Goals

- Train Qwen2.5-1.5B-Instruct with GRPO on HotpotQA, on one A100, in about
  150 steps of 32 questions × 5 rollouts.
- Evaluate EM and searches per question on HotpotQA dev (1,000) and 2Wiki
  (1,000) for: no-search, naive RAG (top-3), and the Search-R1 loop with any
  checkpoint.
- Make the retrieved-token mask easy to find and read in the code, and test it.
- Make a run reproducible from a config file and a seed.
- Leave a one-function seam for alternative rewards.

## Non-goals

- The cost-aware reward, flat-penalty and no-mask runs (later work; only the
  config switches they need are anticipated).
- PPO and a critic, dense retrieval (E5), vLLM, multi-GPU training.
- Bootstrap tests, report figures beyond training curves, the report and video.
- Matching the paper's absolute numbers.

## Anti-goals

- A mask that is silently wrong (for example off by one token at a tag
  boundary). The mask is the paper's contribution and our ablation target.
- Train-time and eval-time code that disagree on the prompt, the answer
  parser or EM.
- Old log-probs that come from a different code path than the training
  forward pass, so that ratios are not exactly 1 before the first update.

## Constraints

- Core components are written by us (course requirement); no verl, no
  authors' repo.
- Development machine is an M2 Pro with 16 GB and no CUDA. It runs unit tests
  and a smoke test with Qwen2.5-0.5B-Instruct. Real runs happen on PACE-ICE,
  launched by the team; this work cannot reach the cluster.
- Deadline: results frozen Wednesday Dec 9 at noon.
- Nothing is committed to git until the user asks.

## Approaches considered

1. **Own loop on Hugging Face `transformers`, one process (chosen).** Rollouts
   use `model.generate` on the same model object that is trained. One copy of
   the trainable weights, no weight syncing, and the whole thing also runs on
   the Mac for a smoke test. Generation is slower than vLLM.
2. **Own loop with vLLM for rollouts.** Several times faster generation, but
   it needs a second copy of the weights reloaded every step, is CUDA-only (no
   local smoke test), and adds moving parts with four days left.
3. **Fork the authors' repo (verl).** Closest to the paper, but built for
   eight GPUs, and the plan rules it out because the course wants the core
   written by us.

Chosen: 1, decided by Claude as a how-it-gets-built call the plan handed over
("write our own loop").

## Decided by the user

- Build both roles A and B in one repo.
- Full fine-tuning of all weights, not LoRA.
- Local smoke test on the Mac is allowed (venv, Qwen2.5-0.5B-Instruct and
  HotpotQA downloaded from Hugging Face).
- Search budget: up to 4 searches plus a final answer-only turn (see Rollout).
- From the plan: GRPO with G = 5, β = 0.001, clip 0.2; Qwen2.5-1.5B-Instruct;
  BM25 (`bm25s`) over HotpotQA distractor paragraphs; top-3 passages;
  EM reward; mask on policy loss and KL; ~150 steps at 32 × 5.

## Design (Claude's calls unless marked above)

### Layout

```
searchr1/
  prompts.py     paper's Table 1 template, wrapped in the Qwen chat template
  data.py        fixed question subsets, corpus construction
  retriever.py   bm25s index, batched top-k search, passage formatting
  em.py          answer extraction, SQuAD-style normalization, exact match
  rollout.py     batched multi-turn generation; segments flagged model/env
  rewards.py     reward(em, n_search, cfg); only "em" implemented
  grpo.py        group advantages, masked clipped loss, masked KL, update
  train.py       CLI: config + seed -> training loop, logs, checkpoints
  eval.py        CLI: no_search | rag | search_r1, base model or checkpoint
configs/         baseline.yaml (A100, 1.5B), smoke.yaml (Mac, 0.5B)
scripts/         build_corpus.py, plot_curves.py, pace_train.sbatch
tests/           unit tests that need no model
requirements.txt pinned versions
```

The plan guessed about 300 lines; with evaluation, baselines and tests this
will be closer to 800.

### Data and corpus

- Sources: `hotpotqa/hotpot_qa` (config `distractor`) and
  `framolfese/2WikiMultihopQA`. Both use the same context format (titles plus
  sentence lists) and both label a question type.
- Fixed subsets, chosen with a data seed that is independent of the run seed:
  4,800 HotpotQA train questions (150 steps × 32, each seen once), 1,000
  HotpotQA validation, 1,000 2Wiki validation.
- One shared corpus: every context paragraph of those 6,800 questions,
  deduplicated by title and text, roughly 60k passages. A passage is the
  title plus its joined sentences.
- All runs and all baselines use this same corpus and index. The gold
  paragraphs of the eval questions are in it by construction; retrieval is
  therefore much easier than open Wikipedia, which the report lists as a
  limitation.
- BM25 with English stopwords and stemming, top-3. Passages are formatted as
  in the paper: `Doc i(Title: "T") text`.

### Rollout (after the paper's Algorithm 1)

- Prompt: the paper's template as the user message, assistant turn left open.
- Budget (decided by the user): up to 4 actions in which searching is
  allowed, then one final answer-only turn. A rollout can therefore make 0–4
  searches and still answer, which is the range the plan's cost reward
  assumes (0.6–1.0 at λ = 0.1). This departs from Algorithm 1, where the 4th
  action would have to be the answer. It is fixed for all runs.
- Each action is one generation chunk that ends at `</search>`, `</answer>`,
  end of sequence, or a per-chunk token cap (256, configurable).
  - Valid `<search>q</search>`: retrieve, append
    `\n\n<information>…</information>\n\n`.
  - `<answer>…</answer>`: trajectory ends.
  - Anything else: append "My action is not correct. Let me rethink."
- In the final turn a `<search>` is not executed; the trajectory ends there.
- `n_search` is the number of searches that were executed (valid query,
  passages returned). It is what the reward function receives and what the
  searches-per-question metric reports. A trajectory with no answer gets
  reward 0.
- A trajectory is a list of segments, each a run of token ids with a flag:
  model-generated, or environment (prompt, information block, rethink text).
  The sampled token ids are kept as generated, never re-tokenized from text,
  so log-probs are computed on exactly the tokens that were sampled.
  Environment text is tokenized separately and concatenated at token level.
- Training rollouts sample at temperature 1.0, top-p 1.0. Evaluation is
  greedy.
- Each turn re-encodes the full context of the still-active trajectories
  (left-padded batch); no cache reuse across turns.

### Loss mask

`mask[t] = 1` exactly where token t was generated by the model, including
closing tags and the end-of-sequence token; 0 on the prompt, on
`<information>` blocks and on rethink text. It is built in one place
(`rollout.py`, from the segment flags) and applied in one place (`grpo.py`),
to both the policy term and the KL term. A config flag turns it off for the
later ablation (mask becomes 1 on everything after the prompt).

### GRPO update

- Reward r = EM ∈ {0, 1} from `rewards.py`.
- Advantage per group of 5: (r − mean) / (std + 1e-6), given to every model
  token of that trajectory. A group with identical rewards contributes no
  policy gradient.
- Old log-probs: one no-grad teacher-forced pass over the 160 trajectories
  before the update, through the same function the training pass uses.
- Loss over masked tokens of a minibatch:
  `−mean(min(ratio·A, clip(ratio, 0.8, 1.2)·A)) + β·KL`, with the KL measured
  against a frozen copy of the initial model (verl's low-variance estimator on
  the sampled tokens). The mean is over all masked tokens in the minibatch,
  as verl does, which is what produced the paper's numbers.
- Two minibatches of 80 per step, one pass (the paper's 512 / 256 gives the
  same two updates per step), each accumulated over micro-batches sized to
  memory.
- AdamW, learning rate 1e-6, warm-up ratio 0.285, gradient clipping 1.0,
  bf16 autocast and gradient checkpointing on CUDA. These are the paper's
  values and are the first knobs to turn if the gate run does not learn.

### Logging and checkpoints

- One JSON line per step: mean reward, mean searches, valid-search rate,
  answered rate, model tokens per trajectory, loss, KL, clip fraction,
  gradient norm, seconds for rollout and update.
- A few full rollouts dumped as text every 10 steps.
- Checkpoints every 50 steps and at the end, weights only, saved in bf16
  (about 3 GB each for 1.5B, so about 9 GB per run). The interval is
  configurable; intermediate checkpoints exist so a collapsed GRPO run can be
  evaluated at its last good step, and can be deleted after evaluation.
- No resume. A run is about 2.5 hours; a killed run is restarted. Optimizer
  and scheduler state are not saved.
- `plot_curves.py` draws reward, searches and response length per step from
  the log.
- No external tracking service.

### Running on PACE

The cluster's details are unknown here (A100 with 40 or 80 GB, walltime,
whether compute nodes reach Hugging Face), so the code does not depend on
them:

- `scripts/prefetch.py` downloads the model and datasets into a cache
  directory from a login node; training and evaluation then run offline from
  that cache.
- Micro-batches are formed by a token budget, with a default sized for a
  40 GB card and a config value to raise it.
- `train.py --max-steps 3` is the shakedown: the team runs it once on the
  GPU before the gate run, to exercise bf16, gradient checkpointing and
  memory on real hardware.
- `requirements.txt` pins everything except `torch`'s CUDA build, which the
  README tells the team to match to the cluster's CUDA module.

### Build order

Training path first, so the gate run can start as early as possible: corpus
and retriever, EM, rollout, mask, GRPO, `train.py`, the sbatch script and the
local smoke test. Then `eval.py` with the two inference baselines and
`plot_curves.py`, while the gate run is training.

### Evaluation

`eval.py` writes one JSON per (model, mode, dataset): EM overall and by
question type, mean searches overall and by type, and a per-question record
(prediction, gold, EM, searches) for later paired tests.

- `no_search`: answer directly inside `<answer>` tags.
- `rag`: top-3 passages for the question up front, then answer.
- `search_r1`: the training rollout loop with greedy decoding. Run on the
  untrained model it gives a "prompt only" row at no extra cost.

### Testing

- Unit tests without a model: EM normalization and answer extraction, action
  parsing, mask construction at tag boundaries, group advantages, retriever
  formatting.
- Local smoke test: Qwen2.5-0.5B-Instruct, tiny corpus, 2 steps of
  2 questions × 2 rollouts, then a 10-question eval in each mode.
- The first run on PACE is launched by the team with `pace_train.sbatch`;
  account, partition and paths in that script are placeholders to fill in.

## Notes from the build (2026-12-06)

- The local smoke test runs on CPU. Full fine-tuning of the 0.5B model plus
  a reference copy does not fit the Mac's GPU memory.
- A search whose query matches nothing returns `No results found.` inside the
  information block and still counts as a search.
- Training questions come from the first HotpotQA train shard (~45k
  questions), which is more than the 4,800 needed.
- Qwen2.5-0.5B-Instruct ignores the `<search>`/`<answer>` tag format with
  this prompt (sampled and greedy). It checks the pipeline but is not a
  usable fallback policy without prompt changes.
- Not exercised here: CUDA, bf16 autocast, and the 1.5B model. The 3-step
  shakedown on the cluster is the first test of those.

## Notes from the first cluster run (2026-12-06)

- transformers 5.x replaces some layers with compiled kernels downloaded
  from the Hub on Linux/CUDA, again at every `train()`/`eval()` switch. The
  compute nodes are offline, so the first shakedown crashed at
  `model.train()`. Models are now loaded with `use_kernels=False`, which
  also keeps sampling and the update on the same code path.
- The Blackwell allocation is a 48 GB slice, not the full 96 GB card. The
  update ran out of memory there. Changes: the vocabulary projection is
  chunked and recomputed in the backward pass, AdamW uses the per-tensor
  implementation, gradients are freed after the update, and `generate()`
  batches are bounded by `gen_token_budget`.
- Untrained Qwen2.5-1.5B-Instruct follows the tag format when decoding
  greedily: 90% of HotpotQA dev rollouts end in an `<answer>` tag with 0.94
  searches per question (EM 0.058; no-search 0.074, naive RAG 0.172).
- With those changes the shakedown passed on the 48 GB slice: 85 s per step
  (rollout 57 s, update 28 s), peak memory 35.5 GB (rollout 35.5, update
  31.4), 73% of sampled rollouts ending in an `<answer>` tag, 0.79 searches
  per rollout.

## Left to the builder

- Micro-batch size and length bucketing for the A100.
- Exact handling when a stop string ends mid-token.
- File formats for the cached corpus and index.
