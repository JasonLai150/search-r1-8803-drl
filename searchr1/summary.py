"""Aggregate evaluation result files: seeds, question types, paired bootstrap."""
from __future__ import annotations

import glob
import json
import os
import random
import re
from collections import defaultdict

TRAINED = re.compile(r"^(?P<run>.+)_s(?P<seed>\d+)_search_r1_(?P<dataset>.+)\.json$")
UNTRAINED = re.compile(r"^untrained_(?P<mode>no_search|rag|search_r1)_(?P<dataset>.+)\.json$")


def load_results(results_dir: str) -> dict:
    """{(system, dataset): {seed: records}}. Untrained systems are named
    'untrained_<mode>' and have the single seed 0."""
    found: dict = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        name = os.path.basename(path)
        m = UNTRAINED.match(name)
        if m:
            key, seed = (f"untrained_{m['mode']}", m["dataset"]), 0
        else:
            m = TRAINED.match(name)
            if not m:
                continue
            key, seed = (m["run"], m["dataset"]), int(m["seed"])
        with open(path) as f:
            found[key][seed] = json.load(f)["records"]
    return dict(found)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def mean_std(values) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value)."""
    values = list(values)
    m = mean(values)
    if len(values) < 2:
        return m, 0.0
    return m, (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def metric_over_seeds(by_seed: dict, key: str, qtype: str | None = None) -> tuple[float, float, int]:
    """Mean, std and number of seeds of a per-question field's average."""
    per_seed = []
    for records in by_seed.values():
        rows = [r for r in records if qtype is None or r["qtype"] == qtype]
        per_seed.append(mean(float(r[key]) for r in rows))
    m, s = mean_std(per_seed)
    return m, s, len(per_seed)


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) over paired items and its 95% bootstrap interval.

    Resamples questions, so the interval covers which questions were asked,
    not run-to-run variation."""
    if len(a) != len(b):
        raise ValueError(f"paired samples differ in length: {len(a)} vs {len(b)}")
    diffs = [y - x for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def paired_fields(base: list[dict], other: list[dict], key: str) -> tuple[list[float], list[float]]:
    """The same field from two result files, checked to be the same questions."""
    if [r["id"] for r in base] != [r["id"] for r in other]:
        raise ValueError("result files do not cover the same questions in the same order")
    return [float(r[key]) for r in base], [float(r[key]) for r in other]
