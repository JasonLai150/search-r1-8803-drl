import json

import pytest

from searchr1.summary import load_results, mean_std, metric_over_seeds, paired_bootstrap, paired_fields


def rec(i, em, n_search=1, qtype="bridge"):
    return {"id": str(i), "em": em, "n_search": n_search, "qtype": qtype}


def write(path, records):
    path.write_text(json.dumps({"meta": {}, "summary": {}, "records": records}))


def test_load_results_groups_runs_seeds_and_untrained_modes(tmp_path):
    write(tmp_path / "baseline_s0_search_r1_hotpot_dev.json", [rec(0, 1.0)])
    write(tmp_path / "baseline_s1_search_r1_hotpot_dev.json", [rec(0, 0.0)])
    write(tmp_path / "cost_l05_s0_search_r1_2wiki_dev.json", [rec(0, 1.0)])
    write(tmp_path / "untrained_no_search_hotpot_dev.json", [rec(0, 0.0, 0)])
    write(tmp_path / "smoke_rag.json", [rec(0, 0.0)])
    results = load_results(str(tmp_path))
    assert set(results) == {("baseline", "hotpot_dev"), ("cost_l05", "2wiki_dev"),
                            ("untrained_no_search", "hotpot_dev")}
    assert set(results[("baseline", "hotpot_dev")]) == {0, 1}


def test_mean_std_uses_the_sample_deviation_and_handles_one_value():
    assert mean_std([0.3]) == (0.3, 0.0)
    m, s = mean_std([0.2, 0.4])
    assert m == pytest.approx(0.3) and s == pytest.approx(0.02 ** 0.5)


def test_metric_over_seeds_averages_per_seed_and_filters_by_type():
    by_seed = {0: [rec(0, 1.0), rec(1, 0.0, qtype="comparison")],
               1: [rec(0, 0.0), rec(1, 0.0, qtype="comparison")]}
    m, s, n = metric_over_seeds(by_seed, "em")
    assert (m, n) == (0.25, 2) and s > 0
    assert metric_over_seeds(by_seed, "em", "comparison")[0] == 0.0


def test_paired_bootstrap_interval_brackets_the_difference_and_is_repeatable():
    a = [0.0] * 60 + [1.0] * 40
    b = [1.0] * 30 + [0.0] * 30 + [1.0] * 40
    d, lo, hi = paired_bootstrap(a, b, n_boot=2000)
    assert d == pytest.approx(0.3)
    assert 0.15 < lo < d < hi < 0.45
    assert paired_bootstrap(a, b, n_boot=2000) == (d, lo, hi)


def test_paired_bootstrap_of_identical_samples_is_exactly_zero():
    assert paired_bootstrap([1.0, 0.0, 1.0], [1.0, 0.0, 1.0], n_boot=200) == (0.0, 0.0, 0.0)


def test_mismatched_pairs_are_rejected():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        paired_fields([rec(0, 1.0)], [rec(1, 1.0)], "em")
