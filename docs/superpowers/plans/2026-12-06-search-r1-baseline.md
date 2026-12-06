# Search-R1 Small-Scale Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A self-written Search-R1 baseline (GRPO, EM reward, retrieved-token loss mask) with BM25 retrieval, evaluation and two inference baselines, runnable on one A100 and smoke-testable on a Mac.

**Architecture:** One Python package, `searchr1/`. Rollouts are lists of token segments flagged model/environment; the loss mask is derived from those flags in one place and applied in one place. Generation is behind a small `Generator` interface so the rollout loop is tested with a scripted generator and no model. Evaluation reuses the rollout loop (0 search actions gives the no-search and RAG baselines).

**Tech Stack:** Python 3.11, PyTorch, Hugging Face `transformers` and `datasets`, `bm25s` + `PyStemmer`, PyYAML, matplotlib, pytest. `uv` for the local venv.

**Spec:** `docs/superpowers/specs/2026-12-06-search-r1-baseline-design.md`

## Global Constraints

- No verl, no authors' repo, no vLLM. Core loop is ours.
- Policy weights stay fp32 (lr 1e-6 updates vanish in bf16); bf16 only via autocast on CUDA. Reference model is frozen and half precision on GPU.
- Paper values: G = 5, β = 0.001, clip 0.2, lr 1e-6, warm-up ratio 0.285, top-3 passages, temperature 1.0, top-p 1.0. Ours: 32 questions × 5 rollouts, 2 minibatches per step, 150 steps.
- Budget: up to 4 actions where search is allowed, then one final answer-only turn.
- Generation must pin `repetition_penalty=1.0`, `top_k=0`, `top_p=1.0`, `temperature=1.0`: Qwen's shipped generation config otherwise changes the sampling distribution and breaks the old-log-prob ratio.
- Sampled token ids are kept as generated; never re-tokenize model text.
- Training and evaluation run offline from a cache once `scripts/prefetch.py` has run.
- No git commits until the user asks (the commit steps below are held).

## Review Focus

1. Search query that is empty or only stopwords: counts as an invalid action or returns passages, never crashes (Task 2, Task 3).
2. Model ends its turn (EOS) or hits the token cap with no closing tag, possibly mid-tag: trajectory stays well formed and the mask stays exact (Task 3).
3. A group whose rewards are all equal (most groups early on): advantage 0, no NaN from std = 0 (Task 4).
4. A minibatch with no masked tokens or all-zero advantages: finite loss, no division by zero (Task 4).
5. A trajectory that would exceed `max_seq_len`: ended with no answer, not passed to the model (Task 3).

---

### Task 1: Scaffolding, config, EM, prompts

**Files:** Create `requirements.txt`, `.gitignore`, `searchr1/__init__.py`, `searchr1/config.py`, `searchr1/em.py`, `searchr1/prompts.py`, `configs/baseline.yaml`, `configs/smoke.yaml`, `tests/test_em.py`, `tests/test_config.py`.

**Interfaces (produces):**
- `config.Config` dataclass with fields: `model_name, data_dir, out_dir, seed, steps, questions_per_step, group_size, minibatches_per_step, lr, warmup_ratio, weight_decay, max_grad_norm, clip_eps, beta, mask_retrieved, reward, top_k, max_search_actions, max_new_tokens_per_turn, max_seq_len, max_passage_words, token_budget, gen_batch_size, ckpt_every, log_rollouts_every, device`; `load_config(path: str, overrides: dict) -> Config` (unknown keys raise).
- `em.normalize_answer(s: str) -> str`, `em.extract_answer(text: str) -> str | None` (last `<answer>…</answer>`), `em.exact_match(pred: str | None, golds: list[str]) -> float`.
- `prompts.SEARCH_R1_TEMPLATE`, `NO_SEARCH_TEMPLATE`, `RAG_TEMPLATE` (each with `{question}`; RAG also `{passages}`), `prompts.RETHINK_TEXT = "My action is not correct. Let me rethink."`, `prompts.build_prompt_ids(tokenizer, user_text: str) -> list[int]` (chat template, generation prompt added).

- [ ] Tests: `normalize_answer("The  Eiffel Tower!") == "eiffel tower"`; `extract_answer("<answer>a</answer> x <answer> b </answer>") == "b"`; missing tag gives `None`; `exact_match(None, ["x"]) == 0.0`; any-of golds; `load_config` applies overrides and rejects unknown keys; `baseline.yaml` holds the Global Constraints values.
- [ ] Run tests, see them fail; implement; run, see them pass.

### Task 2: Data and retriever

**Files:** Create `searchr1/data.py`, `searchr1/retriever.py`, `scripts/build_corpus.py`, `scripts/prefetch.py`, `tests/test_data.py`, `tests/test_retriever.py`.

**Interfaces (produces):**
- `data.Example(id: str, question: str, answers: list[str], qtype: str, dataset: str)`.
- `data.row_to_example(row: dict, dataset: str) -> Example`, `data.row_to_passages(row: dict) -> list[dict]` (`{"title", "text"}`, text = joined sentences).
- `data.pick_subset(n_rows: int, n: int, data_seed: int) -> list[int]` (deterministic, independent of run seed).
- `data.dedup_passages(passages: list[dict]) -> list[dict]` (by title and text, order kept).
- `data.read_jsonl(path) / write_jsonl(path, rows)`, `data.load_examples(path) -> list[Example]`.
- `retriever.BM25Retriever(passages: list[dict], max_passage_words: int)` with `.search(queries: list[str], k: int) -> list[list[dict]]`; `retriever.format_passages(passages: list[dict]) -> str` giving `Doc 1(Title: "T") text\nDoc 2(…`.
- `scripts/build_corpus.py --data-dir data --n-train 4800 --n-dev 1000 --data-seed 0` writes `train.jsonl`, `hotpot_dev.jsonl`, `2wiki_dev.jsonl`, `corpus.jsonl`. Sources: `hotpotqa/hotpot_qa` (`distractor`; train, validation) and `framolfese/2WikiMultihopQA` (validation).
- `scripts/prefetch.py --model … --data-dir …` downloads model and builds data.

- [ ] Tests: a HotpotQA-shaped row converts to the expected `Example` and passages; `pick_subset` is deterministic and changes with the seed; dedup removes exact repeats only; retriever returns the passage containing the query terms first; `k` larger than the corpus returns the whole corpus; empty and stopword-only queries return a list without raising; long passages are cut to `max_passage_words`; format string exact.
- [ ] Fail, implement, pass.

### Task 3: Rollout loop and loss mask

**Files:** Create `searchr1/rollout.py`, `tests/test_rollout.py`.

**Interfaces:**
- Consumes: `Example`, `BM25Retriever`, `format_passages`, `extract_answer`, `RETHINK_TEXT`, `Config`.
- Produces:
  - `Segment(ids: list[int], is_model: bool)`.
  - `Trajectory` with `example, prompt_ids, segments, n_search, n_invalid, answer, done`; methods `input_ids() -> list[int]`, `loss_mask(mask_retrieved: bool) -> list[int]`, `model_token_count() -> int`.
  - `parse_action(text: str) -> tuple[str, str | None]` returning `("search", query)`, `("answer", text)` or `("invalid", None)`; an empty query is invalid.
  - `Generator` protocol: `generate(contexts: list[list[int]], sample: bool) -> list[tuple[list[int], bool]]` (new token ids, and whether the model emitted EOS; EOS token included in the ids when it did).
  - `HFGenerator(model, tokenizer, cfg)` implementing it with batched left-padded `model.generate`, stop strings `</search>` and `</answer>`, pinned sampling settings.
  - `trim_generated(row: list[int], eos_ids: set[int], decode) -> tuple[list[int], bool]` (separates real output from padding when pad id is also an EOS id).
  - `run_rollouts(generator, tokenizer, retriever, examples: list[Example], template: str, cfg, sample: bool, passages_for_prompt: bool = False) -> list[Trajectory]`.

Behavior the tests pin:
- Search chunk: env segment `\n\n<information>{docs}</information>\n\n`.
- Invalid chunk without EOS: env segment `\n{RETHINK_TEXT}\n`. With EOS: env segment is a new user turn carrying `RETHINK_TEXT` plus a fresh assistant header, so the context stays valid chat.
- Actions `0 … max_search_actions-1` may search; one more final chunk may only answer; a search there is not executed and the trajectory ends unanswered.
- `n_search` counts executed searches only.
- A context longer than `max_seq_len - max_new_tokens_per_turn` ends the trajectory.
- `loss_mask(True)`: 1 exactly on model segments. `loss_mask(False)`: 1 on everything after the prompt.

- [ ] Tests with a character-level fake tokenizer and a scripted generator: search → information → answer; decoding the mask-1 tokens equals the concatenated model chunks and decoding mask-0 tokens after the prompt equals the env text; four searches then a final answer gives `n_search == 4`; a fifth search is not executed; invalid then recover; EOS without answer; `max_search_actions=0` gives a single answer-only chunk; overflow ends the trajectory; `trim_generated` cases (stop string then pads, EOS then pads, no stop).
- [ ] Fail, implement, pass.

### Task 4: GRPO update

**Files:** Create `searchr1/rewards.py`, `searchr1/grpo.py`, `tests/test_grpo.py`.

**Interfaces:**
- Consumes: `Trajectory`, `Config`.
- Produces:
  - `rewards.compute_reward(name: str, em: float, n_search: int) -> float` (only `"em"`; unknown name raises).
  - `grpo.group_advantages(rewards: Tensor[n_groups, G], eps: float = 1e-6) -> Tensor` — `(r − mean)/(std + eps)` with unbiased std; `G == 1` returns `r` unchanged.
  - `grpo.make_microbatches(lengths: list[int], token_budget: int) -> list[list[int]]` (length-sorted; `max_len × count ≤ budget`; a single over-budget sequence gets its own batch).
  - `grpo.selected_logprobs(model, input_ids, attention_mask, loss_mask) -> Tensor[n_selected]` — log-prob of each mask-1 token given its prefix, row-major; applies the output head only at selected positions; logits cast to fp32 before `log_softmax`.
  - `grpo.grpo_loss_terms(logp, old_logp, ref_logp, adv, clip_eps, beta) -> tuple[Tensor, dict]` — per-token `−min(ratio·A, clip(ratio)·A) + β·kld`, with `kld = clamp(exp(ref−logp) − (ref−logp) − 1, −10, 10)`; returns the sum and sums for logging.
  - `grpo.grpo_step(model, ref_model, optimizer, scheduler, trajs, rewards: list[float], cfg, rng) -> dict` — shuffles into `minibatches_per_step` minibatches; old and reference log-probs are computed no-grad on the *same micro-batches* used for the update; loss normalized by the minibatch's masked-token count; one optimizer step per minibatch.

- [ ] Tests: advantages for `[1,0,0,0,0]` match the closed form; equal rewards give exact zeros (no NaN); `G = 1`; microbatches cover every index once and respect the budget; on a tiny randomly initialized GPT-2 (built from a config, no download) `selected_logprobs` equals a full `log_softmax` gather; loss terms: `logp == old == ref` gives pg sum `−ΣA` and KL 0; clipping caps the objective for a large ratio with positive advantage; in `grpo_step` on the tiny model the first minibatch reports ratio mean 1 and max deviation < 1e-5, parameters change, and a batch with all-zero advantages or zero masked tokens yields a finite loss.
- [ ] Fail, implement, pass.

### Task 5: Training CLI and local smoke test

**Files:** Create `searchr1/modeling.py`, `searchr1/train.py`, `scripts/plot_curves.py`.

**Interfaces:**
- `modeling.pick_device(name: str) -> torch.device`, `modeling.load_policy(model_name, device)`, `modeling.load_reference(model_name, device)` (frozen; bf16 on CUDA, fp16 on MPS, fp32 on CPU), `modeling.autocast_ctx(device)`.
- `python -m searchr1.train --config configs/baseline.yaml --seed 0 [--max-steps N] [--out-dir D] [key=value …]`.
- Outputs in `out_dir`: `config.json`, `log.jsonl` (one line per step with the spec's fields), `rollouts/step_XXXX.txt`, `ckpt/step_XXXX/` (weights only, bf16 safetensors).
- `scripts/plot_curves.py runs/a/log.jsonl [more…] --out curves.png`: reward, searches, model tokens per step.

- [ ] Run `python -m searchr1.train --config configs/smoke.yaml --max-steps 2` on the Mac with Qwen2.5-0.5B-Instruct. Expected: two log lines with finite loss, `ratio_dev` ≈ 0 for the first minibatch, a rollout dump that shows the tags, a checkpoint directory.
- [ ] Plot the smoke log.

### Task 6: Evaluation and inference baselines

**Files:** Create `searchr1/eval.py`, `tests/test_eval.py`.

**Interfaces:**
- `eval.summarize(records: list[dict]) -> dict` — `em`, `avg_searches`, `answered_rate`, and the same by `qtype`.
- `python -m searchr1.eval --config … --mode no_search|rag|search_r1 --model NAME_OR_CKPT --dataset hotpot_dev|2wiki_dev [--n N] --out results/x.json`. Greedy decoding. `no_search` and `rag` call `run_rollouts` with 0 search actions; `rag` puts the top-3 passages for the question in the prompt and reports 1 search per question.

- [ ] Test `summarize` on hand-built records (overall and per type).
- [ ] Run all three modes for 10 HotpotQA dev questions with the 0.5B model; each writes a JSON with per-question records.

### Task 7: Cluster scripts and README

**Files:** Create `scripts/pace_train.sbatch`, `scripts/pace_eval.sbatch`; rewrite `README.md`.

- [ ] sbatch templates with placeholder account/partition/paths, offline env vars, and the shakedown command (`--max-steps 3`) documented.
- [ ] README: install (including matching `torch` to the cluster's CUDA), prefetch, shakedown, train, eval, plot; what each config value means; known limitations from the spec.
- [ ] Pin `requirements.txt` to the versions the smoke test ran with.
- [ ] Full `pytest` run, all green.
