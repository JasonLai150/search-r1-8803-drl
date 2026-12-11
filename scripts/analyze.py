"""Analysis tables for the report, from the files already in the repo.

    python scripts/analyze.py                          # print
    python scripts/analyze.py --out results/analysis.md

Complements scripts/summarize_results.py (EM, searches, bootstrap) with:

1. answer format, and the trained baseline against the untrained baselines
   on the same questions;
2. the break-even λ of the cost reward per question type, next to what the
   cost runs learned;
3. how closely the trained runs agree, question by question;
4. training dynamics from runs/*/log.jsonl;
5. search behaviour in the sample rollouts written during training, with
   examples where the answer was retrieved but the model still got it wrong.

Uses one seed (--seed, default 0). Needs only the standard library.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from searchr1.analysis import (  # noqa: E402
    agreement, answer_stats, behaviour_stats, break_even_lambda, em_on_reference_answered,
    first_steps_mean, gold_retrieved, last_steps_mean, load_log, moving_average_range,
    one_search_each, parse_rollouts, sample_em, split_by_search,
)
from searchr1.em import extract_answer  # noqa: E402
from searchr1.summary import load_results, paired_bootstrap  # noqa: E402

UNTRAINED = ["untrained_no_search", "untrained_rag", "untrained_search_r1"]
NAMES = {
    "untrained_no_search": "Untrained, no search",
    "untrained_rag": "Untrained, naive RAG",
    "untrained_search_r1": "Untrained, Search-R1 prompt",
    "hotpot_dev": "HotpotQA",
    "2wiki_dev": "2Wiki",
}


def num(x, digits=3):
    if math.isnan(x):  # nothing to average
        return "–"
    return f"{x:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def name(system, configs):
    """Readable name of a system: untrained baselines by mode, trained runs by reward."""
    if system in NAMES:
        return NAMES[system]
    config = configs.get(system, {})
    if config.get("reward") == "em":
        return f"{system} (EM reward)"
    return f"{system} ({config.get('reward')}, λ = {config.get('reward_lambda')})"


def section_answer_format(results, systems, configs, datasets, trained):
    lines = ["## 1. Answer format", "",
             "An answer only counts inside `<answer>` tags, so EM mixes two failures: no tag at all, and "
             "a wrong answer. *EM on answered* is each system's EM on the questions it answered; those "
             "are different questions for each system, so compare systems with the second table.", ""]
    rows = []
    for dataset in datasets:
        for system in systems:
            if (system, dataset) not in results:
                continue
            s = answer_stats(results[(system, dataset)])
            rows.append([name(system, configs), NAMES.get(dataset, dataset), num(s["answered_rate"]),
                         num(s["em"]), num(s["em_answered"]), num(s["answer_words"], 1),
                         num(s["model_tokens"], 0), num(s["searches"], 2)])
    lines += table(["System", "Dataset", "Answered", "EM", "EM on answered", "Answer words",
                    "Model tokens", "Searches / q"], rows)

    lines += ["", "**Trained runs against an untrained baseline on the same questions**: the questions the "
              "untrained system answered, so neither side gets credit for formatting. Paired bootstrap, "
              "95% interval over questions.", ""]
    rows = []
    for reference in ["untrained_rag", "untrained_no_search"]:
        for run in trained:
            for dataset in datasets:
                if (reference, dataset) not in results or (run, dataset) not in results:
                    continue
                ref_em, run_em = em_on_reference_answered(results[(reference, dataset)], results[(run, dataset)])
                diff, lo, hi = paired_bootstrap(ref_em, run_em)
                rows.append([name(reference, configs), name(run, configs), NAMES.get(dataset, dataset),
                             str(len(ref_em)), num(sum(ref_em) / len(ref_em)), num(sum(run_em) / len(run_em)),
                             f"{diff:+.3f} ({lo:+.3f} to {hi:+.3f})"])
    lines += table(["Untrained", "Trained", "Dataset", "Questions", "Untrained EM", "Trained EM",
                    "Trained − untrained"], rows)
    return lines


def section_break_even(results, configs, train_dataset, datasets, baseline, cost_runs):
    lines = ["", "## 2. Break-even λ of the cost reward, by question type", "",
             "With reward EM·(1 − λ·n), one search is worth EM_search·(1 − λ) and skipping it is worth "
             "EM_skip, so skipping pays once λ > 1 − EM_skip / EM_search. EM_search is the baseline's EM "
             "(it searches once on every question). EM_skip is the untrained no-search model's EM on the "
             "questions it answered: a different model, and probably the easier half of the questions, so "
             "the break-even values are rough and were computed after the runs. Read this as a consistency "
             f"check, not a prediction. Only {NAMES.get(train_dataset, train_dataset)} is shown because "
             "training used only its questions; the cost reward never saw the other datasets.", ""]
    base = results.get((baseline, train_dataset))
    no_search = results.get(("untrained_no_search", train_dataset))
    if base is None or no_search is None:
        lines += [f"*Skipped: no {baseline} or untrained no-search results for this seed.*"]
    else:
        rows = []
        for qtype in sorted({r["qtype"] for r in base}):
            em_search = answer_stats(base, qtype)["em"]
            em_skip = answer_stats(no_search, qtype)["em_answered"]
            row = [qtype, str(answer_stats(base, qtype)["n"]), num(em_search), num(em_skip),
                   num(break_even_lambda(em_search, em_skip), 2)]
            for run in cost_runs:
                row.append(num(answer_stats(results[(run, train_dataset)], qtype)["searches"], 2))
            rows.append(row)
        lines += table(["Type", "n", "EM_search (baseline)", "EM_skip (no search, answered)", "Break-even λ"]
                       + [f"{name(r, configs)} searches / q" for r in cost_runs], rows)

    for run in cost_runs:
        lines += ["", f"**{name(run, configs)}: EM on the questions it searched on and on those it skipped.** "
                  "The policy chose which ones to skip, so this is not a controlled comparison. The other "
                  "datasets show what the learned rule does on question types it was never trained on.", ""]
        rows = []
        for dataset in datasets:
            records = results.get((run, dataset))
            if records is None:
                continue
            for qtype in sorted({r["qtype"] for r in records}):
                s = split_by_search(records, qtype)
                rows.append([NAMES.get(dataset, dataset), qtype, str(s["n_searched"]), num(s["em_searched"]),
                             str(s["n_skipped"]), num(s["em_skipped"])])
        lines += table(["Dataset", "Type", "Searched", "EM searched", "Skipped", "EM skipped"], rows)
    return lines


def section_agreement(results, configs, datasets, baseline, trained):
    lines = ["", f"## 3. Agreement with {baseline}, question by question", "",
             "The λ = 0.1 run ends up with the baseline's advantages (section 4) but shares its seed, "
             "starting weights and data order, so its distance from the baseline is a lower bound on "
             "run-to-run noise, not an estimate of it.", ""]
    rows = []
    for run in trained:
        if run == baseline:
            continue
        for dataset in datasets:
            if (run, dataset) not in results or (baseline, dataset) not in results:
                continue
            base, other = results[(baseline, dataset)], results[(run, dataset)]
            a = agreement(base, other)
            largest_gap = 0.0
            for qtype in {r["qtype"] for r in base}:
                gap = abs(answer_stats(other, qtype)["em"] - answer_stats(base, qtype)["em"])
                largest_gap = max(largest_gap, gap)
            rows.append([name(run, configs), NAMES.get(dataset, dataset), num(a["same_answer"]),
                         num(a["same_em"]), num(largest_gap)])
    lines += table(["Run", "Dataset", "Same answer", "Same EM", "Largest per-type EM gap"], rows)
    return lines


def section_dynamics(run_dirs):
    lines = ["", "## 4. Training dynamics", "",
             "First and last 10 steps of `log.jsonl`. *One search each* counts the steps on which every "
             "rollout searched exactly once. On those steps the cost reward is (1 − λ)·EM for every "
             "rollout, and GRPO's (r − mean) / (std + 1e-6) advantage is unchanged by a constant factor, "
             "so the cost reward adds no signal beyond EM. (The same holds for any single group whose 5 "
             "rollouts all searched once, so the step count is a lower bound.) *Groups with signal* counts "
             "the groups, of 32, whose rewards were not all equal, the only ones GRPO learns from. "
             "*Search-rate range* is the lowest and highest 10-step moving average over the last 60 steps.", ""]
    rows = []
    for run_dir in run_dirs:
        log = load_log(os.path.join(run_dir, "log.jsonl"))
        one_each = sum(1 for row in log if one_search_each(row))
        one_each_late = sum(1 for row in log[-50:] if one_search_each(row))
        low, high = moving_average_range(log, "search_rate")

        def change(key, digits):
            return f"{num(first_steps_mean(log, key), digits)} → {num(last_steps_mean(log, key), digits)}"

        rows.append([os.path.basename(run_dir), change("em", 3), change("search_rate", 2),
                     change("model_tokens", 0), change("adv_nonzero_groups", 1),
                     num(last_steps_mean(log, "kl"), 2),
                     f"{one_each} / {len(log)} ({one_each_late} of the last 50)", f"{num(low, 2)}–{num(high, 2)}"])
    lines += table(["Run", "Train EM", "Search rate", "Model tokens / rollout", "Groups with signal",
                    "KL (last 10)", "One search each", "Search-rate range"], rows)
    return lines


def load_samples(run_dir):
    folder = os.path.join(run_dir, "rollouts")
    samples = []
    if not os.path.isdir(folder):
        return samples
    for filename in sorted(os.listdir(folder)):
        if filename.startswith("step_") and filename.endswith(".txt"):
            with open(os.path.join(folder, filename)) as f:
                samples += parse_rollouts(f.read(), int(filename[5:-4]))
    return samples


def section_behaviour(run_dirs, early_max, late_min, max_examples):
    lines = ["", "## 5. Search behaviour in the sample rollouts", "",
             "From `runs/*/rollouts/`: one question × 5 rollouts every 10 steps, sampled during training "
             f"(not greedy evaluation). *Early* is steps ≤ {early_max}, *late* steps ≥ {late_min}. The "
             "sample is a handful of questions, so read this as a description, not a measurement. The "
             "first query is compared with the question both ways: *query from question* is the share of "
             "the query's words found in the question, *question in query* the share of the question's "
             "words found in the query. A copied question scores high on both; a short targeted query "
             "scores high only on the first.", ""]
    rows, examples = [], []
    for run_dir in run_dirs:
        samples = load_samples(run_dir)
        early = [s for s in samples if s["step"] <= early_max]
        late = [s for s in samples if s["step"] >= late_min]
        for phase, subset in [("early", early), ("late", late)]:
            if not subset:
                continue
            b = behaviour_stats(subset)
            rows.append([os.path.basename(run_dir), phase, f"{b['n']} ({b['questions']} questions)",
                         num(b["em"], 2), num(b["search_rate"], 2), num(b["searches"], 2), str(b["max_searches"]),
                         num(b["think_rate"], 2), num(b["query_from_question"], 2),
                         num(b["question_in_query"], 2), num(b["model_words"], 0)])
        seen = set()
        for s in late:
            if s["n_search"] > 0 and sample_em(s) == 0 and gold_retrieved(s) and s["question"] not in seen:
                seen.add(s["question"])
                examples.append((os.path.basename(run_dir), s))
    lines += table(["Run", "Phase", "Rollouts", "EM", "Search rate", "Searches", "Max searches",
                    "Non-empty think", "Query from question", "Question in query", "Model words"], rows)

    lines += ["", "**Late rollouts where a gold answer was in the retrieved passages but the answer was "
              "wrong** (one per run and question):", ""]
    for run, s in examples[:max_examples]:
        lines.append(f"- `{run}`, step {s['step']}: *{s['question']}* Searched `{s['queries'][0]}`, "
                     f"answered **{extract_answer(s['model_text'])}**, gold **{', '.join(s['gold'])}**.")
    if not examples:
        lines.append("- none")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seed", type=int, default=0, help="the seed whose runs are analysed")
    ap.add_argument("--baseline", default="baseline", help="run name the others are compared with")
    ap.add_argument("--train-dataset", default="hotpot_dev",
                    help="dev set from the same dataset as the training questions")
    ap.add_argument("--datasets", nargs="+", default=["hotpot_dev", "2wiki_dev"])
    ap.add_argument("--early-max-step", type=int, default=20)
    ap.add_argument("--late-min-step", type=int, default=110)
    ap.add_argument("--max-examples", type=int, default=6)
    ap.add_argument("--out")
    args = ap.parse_args()

    # {(system, dataset): records} for the chosen seed; untrained systems only have seed 0
    results = {}
    for key, by_seed in load_results(args.results).items():
        seed = 0 if key[0] in UNTRAINED else args.seed
        if seed in by_seed:
            results[key] = by_seed[seed]

    trained = sorted({system for system, _ in results} - set(UNTRAINED))
    trained.sort(key=lambda s: s != args.baseline)  # baseline first
    systems = [s for s in UNTRAINED if any(k[0] == s for k in results)] + trained

    configs, run_dirs = {}, []
    for run in trained:
        run_dir = os.path.join(args.runs, f"{run}_s{args.seed}")
        if os.path.exists(os.path.join(run_dir, "config.json")):
            with open(os.path.join(run_dir, "config.json")) as f:
                configs[run] = json.load(f)
            run_dirs.append(run_dir)
    cost_runs = [r for r in trained if configs.get(r, {}).get("reward") in ("cost", "flat")]

    lines = ["# Analysis", "", f"Generated by `python scripts/analyze.py`. Seed {args.seed} only.", ""]
    lines += section_answer_format(results, systems, configs, args.datasets, trained)
    lines += section_break_even(results, configs, args.train_dataset, args.datasets, args.baseline, cost_runs)
    lines += section_agreement(results, configs, args.datasets, args.baseline, trained)
    lines += section_dynamics(run_dirs)
    lines += section_behaviour(run_dirs, args.early_max_step, args.late_min_step, args.max_examples)

    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
