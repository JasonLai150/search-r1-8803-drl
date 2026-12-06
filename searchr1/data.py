"""Question subsets and the shared passage corpus.

HotpotQA (distractor setting) and 2WikiMultihopQA share one row format: each
question ships ~10 context paragraphs as parallel lists of titles and
sentence lists. The corpus is the union of those paragraphs over every
question we train or evaluate on.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass


@dataclass
class Example:
    id: str
    question: str
    answers: list[str]
    qtype: str  # HotpotQA: bridge | comparison. 2Wiki: compositional | ...
    dataset: str


def row_to_example(row: dict, dataset: str) -> Example:
    return Example(
        id=str(row["id"]),
        question=row["question"].strip(),
        answers=[row["answer"]],
        qtype=row.get("type") or "unknown",
        dataset=dataset,
    )


def row_to_passages(row: dict) -> list[dict]:
    ctx = row["context"]
    passages = []
    for title, sentences in zip(ctx["title"], ctx["sentences"]):
        text = " ".join("".join(sentences).split())
        if text:
            passages.append({"title": title, "text": text})
    return passages


def pick_subset(n_rows: int, n: int, data_seed: int) -> list[int]:
    """Row indices of a fixed subset. Depends on the data seed only, never on
    the run seed, so every run and every baseline sees the same questions."""
    idx = list(range(n_rows))
    random.Random(data_seed).shuffle(idx)
    return idx[: min(n, n_rows)]


def dedup_passages(passages: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in passages:
        key = (p["title"], p["text"])
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def write_jsonl(path: str, rows) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(asdict(row) if isinstance(row, Example) else row) + "\n")


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_examples(path: str) -> list[Example]:
    return [Example(**row) for row in read_jsonl(path)]


# name -> (repo, parquet files, dataset label). Only the files listed are
# downloaded; the first HotpotQA train shard alone has ~45k questions.
SOURCES = {
    "train": ("hotpotqa/hotpot_qa", ["distractor/train-00000-of-00002.parquet"], "hotpotqa"),
    "hotpot_dev": ("hotpotqa/hotpot_qa", ["distractor/validation-00000-of-00001.parquet"], "hotpotqa"),
    "2wiki_dev": ("framolfese/2WikiMultihopQA", ["data/validation-00000-of-00001.parquet"], "2wiki"),
}


def build_all(data_dir: str, n_train: int, n_dev: int, data_seed: int) -> dict:
    """Download the sources, write the fixed subsets and the shared corpus."""
    from datasets import load_dataset  # imported here: tests don't need it

    sizes = {"train": n_train, "hotpot_dev": n_dev, "2wiki_dev": n_dev}
    passages: list[dict] = []
    counts = {}
    for name, (repo, files, label) in SOURCES.items():
        ds = load_dataset(repo, data_files={"data": files}, split="data")
        rows = [ds[i] for i in pick_subset(len(ds), sizes[name], data_seed)]
        write_jsonl(os.path.join(data_dir, f"{name}.jsonl"), [row_to_example(r, label) for r in rows])
        for r in rows:
            passages.extend(row_to_passages(r))
        counts[name] = len(rows)
    corpus = dedup_passages(passages)
    write_jsonl(os.path.join(data_dir, "corpus.jsonl"), corpus)
    counts["corpus"] = len(corpus)
    return counts
