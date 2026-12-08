"""Training curves from one or more log.jsonl files.

    python scripts/plot_curves.py runs/baseline_s0/log.jsonl runs/baseline_s1/log.jsonl --out curves.png
    python scripts/plot_curves.py "Baseline=runs/baseline_s0/log.jsonl" "Cost=runs/cost_s0/log.jsonl"

A run is labelled by its directory name unless given as LABEL=PATH.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# EM, not reward: the reward differs between reward functions, EM does not.
PANELS = [("em", "Train EM"), ("searches", "Searches per rollout"),
          ("model_tokens", "Model tokens per rollout")]


def smooth(values, window):
    if window <= 1:
        return values
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default="curves.png")
    ap.add_argument("--smooth", type=int, default=5, help="trailing mean over this many steps")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, len(PANELS), figsize=(5 * len(PANELS), 3.6))
    for spec in args.logs:
        label, _, path = spec.rpartition("=")
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if not rows:
            print(f"{path}: empty, skipped")
            continue
        label = label or os.path.basename(os.path.dirname(os.path.abspath(path)))
        steps = [r["step"] for r in rows]
        for ax, (key, _) in zip(axes, PANELS):
            ax.plot(steps, smooth([r[key] for r in rows], args.smooth), label=label, linewidth=1.5)
    for ax, (_, title) in zip(axes, PANELS):
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
