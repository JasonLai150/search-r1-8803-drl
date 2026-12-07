"""Decide from a short run's log whether a full run is worth starting.

    python -m searchr1.shakedown runs/baseline_s0_shakedown --time-left 9:41:07

Exit status 0 if every check passes, 1 otherwise. Used by
scripts/pace_pipeline.sbatch between the 3-step shakedown and the real run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

MIN_ANSWERED_RATE = 0.05  # below this the model is not using <answer> tags
MAX_MEMORY_FRACTION = 0.85  # warn above this share of the card's memory
MAX_RATIO_DEV = 0.05  # policy-gradient ratio before the first update must be ~1


def parse_slurm_time(text: str) -> float:
    """Slurm durations ('MM:SS', 'H:MM:SS', 'D-HH:MM:SS') -> seconds."""
    days, _, rest = text.strip().rpartition("-")
    parts = [int(p) for p in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    hours, minutes, seconds = parts
    return float((int(days) if days else 0) * 86400 + hours * 3600 + minutes * 60 + seconds)


def check(records: list[dict], expect_steps: int, planned_steps: int,
          seconds_left: float | None = None) -> tuple[bool, list[str]]:
    """Returns (ok, report lines). FAIL lines make ok False; WARN lines do not."""
    lines: list[str] = []
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        lines.append(f"FAIL  {msg}")

    if len(records) < expect_steps:
        fail(f"only {len(records)} of {expect_steps} steps were logged")
        return ok, lines
    lines.append(f"ok    {len(records)} steps completed")
    mean = lambda key: sum(r[key] for r in records) / len(records)  # noqa: E731

    if any(not math.isfinite(r["loss"]) or not math.isfinite(r["grad_norm"]) for r in records):
        fail("non-finite loss or gradient norm")
    elif any(r["skipped_updates"] for r in records):
        fail("an optimizer update was skipped")
    else:
        lines.append("ok    losses and gradients are finite, no update skipped")

    dev = max(r["ratio_dev_first"] for r in records)
    if dev > MAX_RATIO_DEV:
        fail(f"ratio before the first update deviates from 1 by {dev:.3g} "
             f"(limit {MAX_RATIO_DEV}): old log-probs do not match the sampling policy")
    else:
        lines.append(f"ok    ratio before the first update is 1 (max deviation {dev:.2g})")

    answered = mean("answered_rate")
    if answered < MIN_ANSWERED_RATE:
        fail(f"only {answered:.1%} of rollouts end in an <answer> tag "
             f"(need {MIN_ANSWERED_RATE:.0%}): the model is not following the format")
    else:
        lines.append(f"ok    {answered:.1%} of rollouts end in an <answer> tag")

    signal = sum(r["adv_nonzero_groups"] for r in records)
    if signal == 0:
        fail("no question had both a right and a wrong rollout: there is no learning signal")
    else:
        lines.append(f"ok    {signal} question groups carried a learning signal "
                     f"(mean reward {mean('reward'):.3f})")

    if mean("searches") == 0:
        lines.append("WARN  the model never searched in these steps")
    else:
        lines.append(f"ok    {mean('searches'):.2f} searches per rollout, "
                     f"{mean('search_rate'):.1%} of rollouts searched")

    step_s = mean("rollout_s") + mean("update_s")
    projected = step_s * planned_steps
    lines.append(f"info  {step_s:.0f} s per step (rollout {mean('rollout_s'):.0f} s, "
                 f"update {mean('update_s'):.0f} s); {planned_steps} steps need about {projected / 3600:.1f} h")
    if seconds_left is not None and projected > seconds_left:
        lines.append(f"WARN  that is more than the {seconds_left / 3600:.1f} h left in this job; "
                     "the run will be cut short (checkpoints are kept)")
    if "gpu_mem_gb" in records[-1]:
        peak = max(r["gpu_mem_gb"] for r in records)
        detail = ""
        if "rollout_mem_gb" in records[-1]:
            detail = (f" (rollout {max(r['rollout_mem_gb'] for r in records):.1f}, "
                      f"update {max(r['update_mem_gb'] for r in records):.1f})")
        total = records[-1].get("gpu_total_gb")
        lines.append(f"info  peak GPU memory {peak:.1f} GB{detail}" + (f" of {total:.1f} GB" if total else ""))
        if total and peak > MAX_MEMORY_FRACTION * total:
            lines.append(f"WARN  that is over {MAX_MEMORY_FRACTION:.0%} of the card; longer rollouts later "
                         "in training may run out of memory (lower token_budget / gen_token_budget)")
    return ok, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--time-left", help="Slurm time left in the job, e.g. 9:41:07")
    args = ap.parse_args(argv)

    with open(os.path.join(args.run_dir, "config.json")) as f:
        config = json.load(f)
    log_path = os.path.join(args.run_dir, "log.jsonl")
    records = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            records = [json.loads(line) for line in f if line.strip()]
    seconds_left = parse_slurm_time(args.time_left) if args.time_left else None
    ok, lines = check(records, config["n_steps"], config["steps"], seconds_left)
    print("\n".join(lines))
    print("SHAKEDOWN PASSED" if ok else "SHAKEDOWN FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
