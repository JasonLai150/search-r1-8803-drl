"""Trajectory rewards. The baseline uses exact match only (paper Eq. 4).

This is the one place a reward variant gets added: it receives the EM of the
final answer and the number of searches that were executed.
"""
from __future__ import annotations


def _em(em: float, n_search: int) -> float:
    return em


REWARDS = {"em": _em}


def compute_reward(name: str, em: float, n_search: int) -> float:
    if name not in REWARDS:
        raise ValueError(f"unknown reward {name!r}; available: {sorted(REWARDS)}")
    return float(REWARDS[name](em, n_search))
