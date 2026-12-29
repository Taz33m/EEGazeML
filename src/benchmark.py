"""Measure sensitivity to random seeds and injected contrast on simulated data."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from src.experiment import DEFAULT_SUBJECTS, run_experiment


def trials(seeds, subjects=DEFAULT_SUBJECTS):
    """Use the same subjects and split for all three contrasts within a seed."""
    for seed in seeds:
        held_out = None
        for effect in ("none", "standard", "strong"):
            result = run_experiment(seed=seed, subjects=subjects, effect=effect).report
            if held_out is None:
                held_out = result["test_subjects"]
            if held_out != result["test_subjects"]:
                raise ValueError(
                    f"Subject split changed across contrasts for seed {seed}."
                )
            yield {
                "seed": seed,
                "effect": effect,
                "test_subjects": len(held_out),
                "accuracy": result["metrics"]["accuracy"],
                "macro_f1": result["metrics"]["macro_f1"],
                "baseline_accuracy": result["baseline_metrics"]["accuracy"],
            }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, default=10, help="Number of seeds, starting with zero."
    )
    parser.add_argument("--csv", type=Path, help="Optional path for per-run results.")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("Use at least one seed.")
    rows = list(trials(range(args.seeds)))
    print(
        f"Simulated data only · {DEFAULT_SUBJECTS} paired subjects per seed · seeds 0–{args.seeds - 1}"
    )
    print("Contrast    Mean accuracy  Min–max accuracy  Mean macro F1   Majority")
    for effect in dict.fromkeys(row["effect"] for row in rows):
        subset = [r for r in rows if r["effect"] == effect]
        scores = [r["accuracy"] for r in subset]
        macro = mean(r["macro_f1"] for r in subset)
        baseline = mean(r["baseline_accuracy"] for r in subset)
        print(
            f"{effect:10}  {mean(scores):>13.1%}  {min(scores):>6.1%}–{max(scores):<9.1%}"
            f"  {macro:>13.3f}  {baseline:>9.1%}"
        )
    if args.csv:
        try:
            args.csv.parent.mkdir(exist_ok=True, parents=True)
            with args.csv.open("x", newline="", encoding="utf-8") as target:
                writer = csv.DictWriter(target, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        except OSError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
