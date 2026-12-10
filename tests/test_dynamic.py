"""Dynamic sampling keeps groups whose rollouts got different rewards."""
import pytest

from searchr1.train import select_mixed_groups


def test_uniform_groups_are_dropped_and_order_is_kept():
    # Groups of 5: mixed, all correct, all wrong, mixed again.
    rewards = [1, 0, 1, 1, 0,  1, 1, 1, 1, 1,  0, 0, 0, 0, 0,  0, 1, 0, 0, 1]
    assert select_mixed_groups(rewards, group_size=5, limit=32) == [
        0, 1, 2, 3, 4,
        15, 16, 17, 18, 19,
    ]


def test_the_limit_counts_groups_and_stops():
    rewards = [1, 0, 1, 0, 1, 0]  # three mixed groups of 2
    assert select_mixed_groups(rewards, group_size=2, limit=2) == [0, 1, 2, 3]


def test_a_shared_search_cost_is_uniform_too():
    # All five searched once and answered correctly: reward 0.5, advantage 0.
    # The next question mixes a correct search (0.5) with a wrong one (0).
    same = [0.5, 0.5, 0.5, 0.5, 0.5]
    mixed = [0.5, 0.0, 0.5, 0.5, 0.5]
    assert select_mixed_groups(same + mixed, group_size=5, limit=32) == [5, 6, 7, 8, 9]


def test_nothing_to_learn_returns_no_indices():
    assert select_mixed_groups([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], group_size=5, limit=32) == []


def test_a_ragged_batch_is_rejected():
    with pytest.raises(ValueError, match="groups of 5"):
        select_mixed_groups([1, 0, 1], group_size=5, limit=32)
