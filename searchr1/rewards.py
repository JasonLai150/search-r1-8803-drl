"""Trajectory rewards.

Every reward receives the EM of the final answer, the number of searches that
were executed, and the search-cost weight lambda (`reward_lambda`).

    em    EM                     the Search-R1 baseline (paper Eq. 4)
    cost  EM * (1 - lambda * n)  our modification: searching only costs when
                                 the answer is right, so a right answer always
                                 beats a wrong one
    flat  EM - lambda * n        comparison: also punishes searches that end
                                 in a wrong answer
"""
from __future__ import annotations


def _em(em: float, n_search: int, lam: float) -> float:
    return em


def _cost(em: float, n_search: int, lam: float) -> float:
    return em * (1.0 - lam * n_search)


def _flat(em: float, n_search: int, lam: float) -> float:
    return em - lam * n_search


REWARDS = {"em": _em, "cost": _cost, "flat": _flat}


def compute_reward(name: str, em: float, n_search: int, lam: float = 0.1) -> float:
    if name not in REWARDS:
        raise ValueError(f"unknown reward {name!r}; available: {sorted(REWARDS)}")
    return float(REWARDS[name](em, n_search, lam))
