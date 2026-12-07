import json

import pytest

from searchr1.shakedown import check, main, parse_slurm_time


def rec(**kw):
    base = dict(loss=0.01, grad_norm=0.5, skipped_updates=0, ratio_dev_first=0.0,
                answered_rate=0.6, adv_nonzero_groups=5, reward=0.1, searches=0.4,
                search_rate=0.3, rollout_s=40.0, update_s=20.0, gpu_mem_gb=31.2)
    base.update(kw)
    return base


def test_healthy_run_passes_and_reports_time():
    ok, lines = check([rec()] * 3, expect_steps=3, planned_steps=150, seconds_left=10 * 3600)
    assert ok
    assert any("60 s per step" in line and "2.5 h" in line for line in lines)
    assert not any(line.startswith(("FAIL", "WARN")) for line in lines)


@pytest.mark.parametrize("override,needle", [
    (dict(answered_rate=0.0), "not following the format"),
    (dict(adv_nonzero_groups=0), "no learning signal"),
    (dict(ratio_dev_first=0.3), "old log-probs"),
    (dict(loss=float("nan")), "non-finite"),
    (dict(skipped_updates=1), "skipped"),
])
def test_each_failure_is_caught(override, needle):
    ok, lines = check([rec(**override)] * 3, 3, 150)
    assert not ok
    assert any(line.startswith("FAIL") and needle in line for line in lines)


def test_missing_steps_fail():
    ok, lines = check([rec()], expect_steps=3, planned_steps=150)
    assert not ok and "only 1 of 3 steps" in lines[0]


def test_no_searches_and_short_time_only_warn():
    ok, lines = check([rec(searches=0.0, search_rate=0.0)] * 3, 3, 150, seconds_left=3600)
    assert ok
    assert sum(line.startswith("WARN") for line in lines) == 2


@pytest.mark.parametrize("text,seconds", [
    ("9:41:07", 9 * 3600 + 41 * 60 + 7), ("41:07", 41 * 60 + 7), ("1-02:00:00", 93600), ("0:05", 5)])
def test_parse_slurm_time(text, seconds):
    assert parse_slurm_time(text) == seconds


def test_cli_exit_status(tmp_path, capsys):
    (tmp_path / "config.json").write_text(json.dumps({"n_steps": 3, "steps": 150}))
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(rec()) for _ in range(3)) + "\n")
    assert main([str(tmp_path), "--time-left", "9:00:00"]) == 0
    assert "SHAKEDOWN PASSED" in capsys.readouterr().out
    (tmp_path / "log.jsonl").write_text(json.dumps(rec(answered_rate=0.0)) + "\n")
    assert main([str(tmp_path)]) == 1
    assert "SHAKEDOWN FAILED" in capsys.readouterr().out
