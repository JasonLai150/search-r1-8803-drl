"""Markdown tables from the files in results/.

    python scripts/summarize_results.py                      # print
    python scripts/summarize_results.py --out results/summary.md

Trained runs are read from <run>_s<seed>_search_r1_<dataset>.json and
averaged over seeds; the paired bootstrap compares each run with the
baseline run of the same seed.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from searchr1.summary import load_results, metric_over_seeds, paired_bootstrap, paired_fields  # noqa: E402

UNTRAINED_ORDER = ["untrained_no_search", "untrained_rag", "untrained_search_r1"]


def fmt(m: float, s: float, n_seeds: int, digits: int = 3) -> str:
    return f"{m:.{digits}f} ± {s:.{digits}f}" if n_seeds > 1 else f"{m:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--baseline", default="baseline", help="run name the others are compared with")
    ap.add_argument("--datasets", nargs="+", default=["hotpot_dev", "2wiki_dev"])
    ap.add_argument("--out")
    args = ap.parse_args()

    results = load_results(args.results)
    systems = sorted({system for system, _ in results})
    trained = [s for s in systems if not s.startswith("untrained_")]
    trained.sort(key=lambda s: (s != args.baseline, s))
    order = [s for s in UNTRAINED_ORDER if s in systems] + trained
    lines: list[str] = []

    lines += ["## Overall", "",
              "| System | Seeds | " + " | ".join(f"{d} EM | {d} searches" for d in args.datasets) + " |",
              "|---|---|" + "---|---|" * len(args.datasets)]
    for system in order:
        cells, seeds = [], 0
        for dataset in args.datasets:
            by_seed = results.get((system, dataset))
            if not by_seed:
                cells += ["–", "–"]
                continue
            em, em_sd, seeds = metric_over_seeds(by_seed, "em")
            ns, ns_sd, _ = metric_over_seeds(by_seed, "n_search")
            cells += [fmt(em, em_sd, seeds), fmt(ns, ns_sd, seeds, 2)]
        lines.append(f"| {system} | {seeds} | " + " | ".join(cells) + " |")

    for dataset in args.datasets:
        present = [s for s in trained if (s, dataset) in results]
        if not present:
            continue
        first = next(iter(results[(present[0], dataset)].values()))
        qtypes = sorted({r["qtype"] for r in first})
        lines += ["", f"## By question type: {dataset}", "",
                  "| Type | n | " + " | ".join(f"{s} EM | {s} searches" for s in present) + " |",
                  "|---|---|" + "---|---|" * len(present)]
        for qtype in qtypes:
            cells = []
            for system in present:
                by_seed = results[(system, dataset)]
                em, em_sd, seeds = metric_over_seeds(by_seed, "em", qtype)
                ns, ns_sd, _ = metric_over_seeds(by_seed, "n_search", qtype)
                cells += [fmt(em, em_sd, seeds), fmt(ns, ns_sd, seeds, 2)]
            n = sum(r["qtype"] == qtype for r in first)
            lines.append(f"| {qtype} | {n} | " + " | ".join(cells) + " |")

    lines += ["", f"## Paired bootstrap against {args.baseline} (same seed, 95% interval over questions)", "",
              "| Run | Seed | Dataset | EM difference | Searches difference |", "|---|---|---|---|---|"]
    for system in trained:
        if system == args.baseline:
            continue
        for dataset in args.datasets:
            for seed, records in sorted(results.get((system, dataset), {}).items()):
                base = results.get((args.baseline, dataset), {}).get(seed)
                if base is None:
                    continue
                cells = []
                for key in ("em", "n_search"):
                    d, lo, hi = paired_bootstrap(*paired_fields(base, records, key))
                    cells.append(f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})")
                lines.append(f"| {system} | {seed} | {dataset} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
