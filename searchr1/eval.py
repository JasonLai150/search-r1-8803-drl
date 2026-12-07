"""Evaluate a model (base or checkpoint) with greedy decoding.

    python -m searchr1.eval --config configs/baseline.yaml --mode search_r1 \
        --model runs/baseline_s0/ckpt/step_0150 --dataset hotpot_dev --out results/s0_hotpot.json

Modes:
    no_search   answer directly, no retrieval
    rag         top-k passages for the question up front, then answer
    search_r1   the training rollout loop (the model decides when to search)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections import defaultdict

from .config import load_config, parse_overrides
from .data import load_examples, read_jsonl
from .em import exact_match
from .modeling import load_policy, load_tokenizer, pick_device
from .prompts import NO_SEARCH_TEMPLATE, RAG_TEMPLATE, SEARCH_R1_TEMPLATE
from .retriever import BM25Retriever
from .rollout import HFGenerator, run_rollouts

MODES = {
    # mode: (template, searching allowed, passages in the prompt)
    "no_search": (NO_SEARCH_TEMPLATE, False, False),
    "rag": (RAG_TEMPLATE, False, True),
    "search_r1": (SEARCH_R1_TEMPLATE, True, False),
}
DATASETS = ("hotpot_dev", "2wiki_dev")


def _stats(records: list[dict]) -> dict:
    n = len(records)
    return {
        "n": n,
        "em": sum(r["em"] for r in records) / n,
        "avg_searches": sum(r["n_search"] for r in records) / n,
        "answered_rate": sum(r["answered"] for r in records) / n,
    }


def summarize(records: list[dict]) -> dict:
    """EM, searches per question and answered rate: overall and by question type."""
    if not records:
        raise ValueError("no records to summarize")
    by_type = defaultdict(list)
    for r in records:
        by_type[r["qtype"]].append(r)
    return {**_stats(records), "by_type": {k: _stats(v) for k, v in sorted(by_type.items())}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=sorted(MODES))
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--model", help="model name or checkpoint directory (default: config's model_name)")
    ap.add_argument("--n", type=int, help="evaluate only the first N questions")
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, parse_overrides(args.overrides))
    template, can_search, passages_in_prompt = MODES[args.mode]
    if not can_search:
        cfg = dataclasses.replace(cfg, max_search_actions=0)  # one answer-only chunk
    model_name = args.model or cfg.model_name
    device = pick_device(cfg.device)

    tokenizer = load_tokenizer(model_name)
    model = load_policy(model_name, device, train=False)
    retriever = BM25Retriever(read_jsonl(os.path.join(cfg.data_dir, "corpus.jsonl")), cfg.max_passage_words)
    examples = load_examples(os.path.join(cfg.data_dir, f"{args.dataset}.jsonl"))
    if args.n:
        examples = examples[: args.n]
    generator = HFGenerator(model, tokenizer, cfg)

    records = []
    t0 = time.time()
    for start in range(0, len(examples), cfg.gen_batch_size):
        chunk = examples[start : start + cfg.gen_batch_size]
        trajs = run_rollouts(generator, tokenizer, retriever, chunk, template, cfg,
                             sample=False, passages_for_prompt=passages_in_prompt)
        for t in trajs:
            records.append({
                "id": t.example.id,
                "question": t.example.question,
                "qtype": t.example.qtype,
                "gold": t.example.answers,
                "prediction": t.answer,
                "em": exact_match(t.answer, t.example.answers),
                # Naive RAG retrieves exactly once, outside the model's control.
                "n_search": 1 if passages_in_prompt else t.n_search,
                "answered": t.answer is not None,
                "stop_reason": t.stop_reason,
                "model_tokens": t.model_token_count(),
            })
        print(f"{len(records)}/{len(examples)} em so far {sum(r['em'] for r in records) / len(records):.3f}",
              flush=True)

    summary = summarize(records)
    result = {
        "meta": {"model": model_name, "mode": args.mode, "dataset": args.dataset,
                 "device": str(device), "seconds": round(time.time() - t0, 1),
                 "config": dataclasses.asdict(cfg)},
        "summary": summary,
        "records": records,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # Written to a new file and renamed: overwriting in place on the cluster's
    # Lustre scratch once left a result padded with NUL bytes.
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, args.out)
    print(f"{args.mode} on {args.dataset}: EM {summary['em']:.3f}, "
          f"{summary['avg_searches']:.2f} searches/question, answered {summary['answered_rate']:.2f} "
          f"-> {args.out}")
    for qtype, s in summary["by_type"].items():
        print(f"  {qtype:18s} n={s['n']:4d} EM {s['em']:.3f} searches {s['avg_searches']:.2f}")


if __name__ == "__main__":
    main()
