import pytest

from searchr1.eval import MODES, summarize


def rec(qtype, em, n_search, answered=True):
    return {"qtype": qtype, "em": em, "n_search": n_search, "answered": answered}


def test_summarize_overall_and_by_type():
    out = summarize([
        rec("bridge", 1.0, 2),
        rec("bridge", 0.0, 3),
        rec("comparison", 1.0, 0),
        rec("comparison", 0.0, 1, answered=False),
    ])
    assert out["n"] == 4
    assert out["em"] == 0.5
    assert out["avg_searches"] == 1.5
    assert out["answered_rate"] == 0.75
    assert out["by_type"]["bridge"] == {"n": 2, "em": 0.5, "avg_searches": 2.5, "answered_rate": 1.0}
    assert out["by_type"]["comparison"] == {"n": 2, "em": 0.5, "avg_searches": 0.5, "answered_rate": 0.5}


def test_summarize_rejects_no_records():
    with pytest.raises(ValueError):
        summarize([])


def test_only_search_r1_mode_may_search():
    assert {m: can for m, (_, can, _) in MODES.items()} == {
        "no_search": False, "rag": False, "search_r1": True}
    assert [m for m, (_, _, passages) in MODES.items() if passages] == ["rag"]
