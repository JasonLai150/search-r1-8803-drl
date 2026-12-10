"""Analysis behind the report: answer format, the break-even point of the
search-cost reward, training dynamics and search behaviour in the sample
rollouts.

Reads only files already in the repo (results/*.json, runs/*/log.jsonl,
runs/*/rollouts/*.txt), so it runs without torch or a GPU.
"""
from __future__ import annotations

import ast
import json
import math
import re

from searchr1.em import exact_match, extract_answer, normalize_answer
from searchr1.summary import mean

# --------------------------------------------------------------------------
# Evaluation records (results/*.json)


def answer_stats(records: list[dict], qtype: str | None = None) -> dict:
    """Answered rate, EM, EM on answered questions, answer length and searches
    of one system, over all questions or one question type."""
    rows = [r for r in records if qtype is None or r["qtype"] == qtype]
    answered = [r for r in rows if r["answered"]]
    return {
        "n": len(rows),
        "answered_rate": mean(1.0 if r["answered"] else 0.0 for r in rows),
        "em": mean(r["em"] for r in rows),
        "em_answered": mean(r["em"] for r in answered),
        "answer_words": mean(len(r["prediction"].split()) for r in answered),
        "model_tokens": mean(r["model_tokens"] for r in rows),
        "searches": mean(r["n_search"] for r in rows),
    }


def same_questions(a: list[dict], b: list[dict]) -> None:
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("result files do not cover the same questions in the same order")


def em_on_reference_answered(reference: list[dict], records: list[dict]) -> tuple[list[float], list[float]]:
    """EM of the reference system and of another system, both on the questions
    the reference answered.

    Comparing each system's EM on its own answered questions is not fair: an
    untrained model answers only about half the questions, probably the
    easier half. Here both systems are scored on the same questions, so the
    two lists can go into a paired bootstrap."""
    same_questions(reference, records)
    ref_em, other_em = [], []
    for ref, other in zip(reference, records):
        if ref["answered"]:
            ref_em.append(float(ref["em"]))
            other_em.append(float(other["em"]))
    return ref_em, other_em


def split_by_search(records: list[dict], qtype: str | None = None) -> dict:
    """EM on the questions the policy searched on and on those it skipped."""
    searched, skipped = [], []
    for r in records:
        if qtype is not None and r["qtype"] != qtype:
            continue
        if r["n_search"] > 0:
            searched.append(r["em"])
        else:
            skipped.append(r["em"])
    return {"n_searched": len(searched), "em_searched": mean(searched),
            "n_skipped": len(skipped), "em_skipped": mean(skipped)}


def break_even_lambda(em_search: float, em_skip: float) -> float:
    """The λ above which skipping the one search pays under EM·(1 − λ·n).

    One search earns em_search·(1 − λ) on average and skipping it earns
    em_skip, so skipping pays once λ > 1 − em_skip / em_search. Returns 0 if
    the search does not help at all, and nan if there is nothing to compare."""
    if math.isnan(em_search) or math.isnan(em_skip) or em_search <= 0:
        return float("nan")
    return max(0.0, 1.0 - em_skip / em_search)


def agreement(a: list[dict], b: list[dict]) -> dict:
    """Share of questions on which two systems give the same (normalized)
    answer, and the same EM."""
    same_questions(a, b)
    same_answer, same_em = 0, 0
    for x, y in zip(a, b):
        px = normalize_answer(x["prediction"]) if x["answered"] else None
        py = normalize_answer(y["prediction"]) if y["answered"] else None
        if px == py:
            same_answer += 1
        if x["em"] == y["em"]:
            same_em += 1
    return {"same_answer": same_answer / len(a), "same_em": same_em / len(a)}


# --------------------------------------------------------------------------
# Training logs (runs/<run>/log.jsonl, one line per step)


def load_log(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def one_search_each(row: dict) -> bool:
    """Every rollout of the step searched exactly once: all of them searched
    (search_rate 1) and the mean number of searches is 1. Both are averages
    over 160 integers, so 1.0 comes out exactly."""
    return row["search_rate"] == 1.0 and row["searches"] == 1.0


def first_steps_mean(rows: list[dict], key: str, k: int = 10) -> float:
    return mean(r[key] for r in rows[:k])


def last_steps_mean(rows: list[dict], key: str, k: int = 10) -> float:
    return mean(r[key] for r in rows[-k:])


def moving_average_range(rows: list[dict], key: str, width: int = 10, last: int = 60) -> tuple[float, float]:
    """Lowest and highest `width`-step moving average whose window lies in the
    last `last` steps."""
    averages = []
    first_end = max(width, len(rows) - last + width)
    for end in range(first_end, len(rows) + 1):
        averages.append(mean(r[key] for r in rows[end - width:end]))
    return min(averages), max(averages)


# --------------------------------------------------------------------------
# Sample rollouts written during training (runs/<run>/rollouts/step_XXXX.txt)


def parse_rollouts(text: str, step: int) -> list[dict]:
    """The samples in one rollouts file.

    Each sample is a '### question: ...' line, a '### gold: [...] | predicted:
    ... | reward: r | searches: n | type: t | stop: s' line, then segments
    headed '--- MODEL ---' or '--- ENV (masked) ---', and a line of '='."""
    samples = []
    sample = None
    segment = None  # which text field the current lines belong to
    for line in text.split("\n"):
        if line.startswith("### question: "):
            sample = {"step": step, "question": line[len("### question: "):].strip(),
                      "model_text": "", "env_text": ""}
            segment = None
        elif line.startswith("### gold: ") and sample is not None:
            # the predicted answer is free text, so take the fixed fields from the right
            left, reward, searches, qtype, stop = line.rsplit(" | ", 4)
            gold = left[len("### gold: "):].split(" | predicted: ")[0]
            sample["gold"] = ast.literal_eval(gold)
            sample["reward"] = float(reward.split(": ")[1])
            sample["n_search"] = int(searches.split(": ")[1])
            sample["qtype"] = qtype.split(": ")[1]
            sample["stop"] = stop.split(": ")[1].strip()
        elif line == "--- MODEL ---":
            segment = "model_text"
        elif line == "--- ENV (masked) ---":
            segment = "env_text"
        elif line.startswith("====="):
            if sample is not None and "gold" in sample:
                samples.append(sample)
            sample = None
        elif sample is not None and segment is not None:
            sample[segment] += line + "\n"
    if sample is not None and "gold" in sample:
        samples.append(sample)

    for s in samples:
        s["queries"] = [q.strip() for q in re.findall(r"<search>(.*?)</search>", s["model_text"], re.S)]
        s["thoughts"] = [t.strip() for t in re.findall(r"<think>(.*?)</think>", s["model_text"], re.S)]
    return samples


def sample_em(sample: dict) -> float:
    """EM of the sample's final answer. Under the cost reward the logged
    reward is not EM, so it is recomputed from the text."""
    return exact_match(extract_answer(sample["model_text"]), sample["gold"])


def word_overlap(a: str, b: str) -> float:
    """Share of the words of `a` that also appear in `b`, after SQuAD
    normalization. 0 if `a` has no words."""
    a_words = normalize_answer(a).split()
    b_words = set(normalize_answer(b).split())
    if not a_words:
        return 0.0
    return sum(1 for w in a_words if w in b_words) / len(a_words)


def gold_retrieved(sample: dict) -> bool:
    """A gold answer appears, as whole words, in the retrieved passages.
    Punctuation becomes a space first, so 'Eskimo.</information>' still
    contains 'Eskimo'."""
    passages = " " + normalize_answer(re.sub(r"[^\w\s]", " ", sample["env_text"])) + " "
    for gold in sample["gold"]:
        g = normalize_answer(re.sub(r"[^\w\s]", " ", gold))
        if g and " " + g + " " in passages:
            return True
    return False


def behaviour_stats(samples: list[dict]) -> dict:
    """Search and reasoning behaviour of a set of sample rollouts. The query
    is compared with the question both ways: a short targeted query is made
    of question words too, but covers few of them; a copied question covers
    most of them."""
    with_query = [s for s in samples if s["queries"] and normalize_answer(s["queries"][0])]
    return {
        "n": len(samples),
        "questions": len({(s["step"], s["question"]) for s in samples}),
        "em": mean(sample_em(s) for s in samples),
        "search_rate": mean(1.0 if s["n_search"] > 0 else 0.0 for s in samples),
        "searches": mean(s["n_search"] for s in samples),
        "max_searches": max(s["n_search"] for s in samples),
        "think_rate": mean(1.0 if any(s["thoughts"]) else 0.0 for s in samples),
        "query_from_question": mean(word_overlap(s["queries"][0], s["question"]) for s in with_query),
        "question_in_query": mean(word_overlap(s["question"], s["queries"][0]) for s in with_query),
        "model_words": mean(len(s["model_text"].split()) for s in samples),
    }
