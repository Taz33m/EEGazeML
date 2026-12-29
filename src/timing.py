"""Run four fixed half-minute MDM diagnostics on the paired EEGMat recordings.

Default replay fits from saved half-minute matrices. Rebuilding requires
--edf-dir and a new --output path. The controls examine within-run drift.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src import covariance as mdm
from src.study import (
    CHANNELS,
    CONDITIONS,
    DURATION,
    SUBJECTS,
    read_minute,
    verified_paths,
)

REPORT = Path(__file__).resolve().parents[1] / "study" / "timing.json"
HALVES = ("first", "second")
PROTOCOL = {
    **mdm.PROTOCOL,
    "duration_seconds": DURATION // 2,
    "starts_seconds": [0, DURATION // 2],
    "aggregation": "Affine-invariant Riemannian means within half, then within class",
    "evaluation": "Both records held out together, one participant per fold, fit each task separately",
    "margin": "Distance to first listed label minus distance to second listed label",
}


def measure(minute):
    """Split 30 independently filtered windows, never a fitted minute matrix."""
    covariances = mdm.window_covariances(minute)
    return {
        label: mdm.riemannian_mean(block)[mdm.TRIANGLE].tolist()
        for label, block in zip(HALVES, np.split(covariances, 2), strict=True)
    }


def task_inputs(halves):
    """Create four views on the same participant × condition × time array."""
    if not isinstance(halves, dict) or set(halves) != set(SUBJECTS):
        raise ValueError("Expected all 36 participants.")
    for subject, pair in halves.items():
        if (
            not isinstance(pair, dict)
            or set(pair) != set(CONDITIONS)
            or any(
                not isinstance(item, dict) or set(item) != set(HALVES)
                for item in pair.values()
            )
        ):
            raise ValueError(f"Expected both halves of both recordings for {subject}.")

    for half in HALVES:
        recordings = {
            sid: {condition: halves[sid][condition][half] for condition in CONDITIONS}
            for sid in SUBJECTS
        }
        yield f"condition_{half}", CONDITIONS, recordings
    for condition in CONDITIONS:
        recordings = {sid: halves[sid][condition] for sid in SUBJECTS}
        yield f"timing_{condition}", HALVES, recordings


def build(edf_dir, *, check_reference=False):
    halves = {sid: {} for sid in SUBJECTS}
    for subject, condition, path in verified_paths(edf_dir):
        halves[subject][condition] = measure(read_minute(path))
    tasks = {}
    for name, labels, inputs in task_inputs(halves):
        tasks[name] = {
            "labels": list(labels),
            "predictions": mdm.predict(
                inputs, labels=labels, check_reference=check_reference
            ),
        }
    return {
        "method": "mdm_timing",
        "attribution": mdm.ATTRIBUTION,
        "channels": list(CHANNELS),
        "protocol": PROTOCOL,
        "half_covariances": halves,
        "tasks": tasks,
    }


def replay(report, *, check_reference=False):
    if (
        not isinstance(report, dict)
        or report.get("method") != "mdm_timing"
        or report.get("protocol") != PROTOCOL
        or report.get("channels") != list(CHANNELS)
    ):
        raise ValueError("Unexpected timing protocol or channel order.")
    tasks = report.get("tasks")
    views = list(task_inputs(report.get("half_covariances")))
    if not isinstance(tasks, dict) or set(tasks) != {name for name, _, _ in views}:
        raise ValueError("Expected all four timing tasks.")
    results = {}
    for name, labels, inputs in views:
        task = tasks[name]
        if not isinstance(task, dict) or task.get("labels") != list(labels):
            raise ValueError(f"Invalid labels for {name}.")
        try:
            results[name] = mdm.verify_rows(
                inputs,
                task.get("predictions"),
                labels=labels,
                check_reference=check_reference,
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} failed verification: {exc}") from exc
    return results


def show_results(results):
    print(
        "Task                   Correct    Accuracy    Both    One    Neither    Ranked"
    )
    for name, rows in results.items():
        hits = [r["condition"] == r["prediction"] for r in rows]
        pair_counts = [a + b for a, b in zip(hits[::2], hits[1::2], strict=True)]
        ranked = sum(
            b["margin"] > a["margin"]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        )
        print(
            f"{name:<21} {sum(hits):>3}/72     {sum(hits) / len(hits):>6.1%}"
            f"    {pair_counts.count(2):>4}   {pair_counts.count(1):>4}    {pair_counts.count(0):>4}     {ranked:>5}"
        )
    print("Pair columns count participants with two, one or zero correct decisions.")
    print(
        "Ranked counts pairs where arithmetic or the second half got the higher margin."
    )
    print("Within-run timing cannot separate the effect of recording baseline first.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--report", type=Path, default=REPORT)
    source.add_argument("--edf-dir", type=Path)
    parser.add_argument("--output", type=Path, help="new JSON file for a rebuild")
    parser.add_argument(
        "--check-pyriemann",
        action="store_true",
        help="compare with optional pyRiemann 0.12",
    )
    args = parser.parse_args(argv)
    if bool(args.edf_dir) != bool(args.output) or (
        args.output and args.output.suffix != ".json"
    ):
        parser.error("Use --edf-dir together with --output NEW_FILE.json.")
    try:
        if args.edf_dir:
            if args.output.exists():
                raise FileExistsError(f"Refusing to overwrite {args.output}.")
            report = build(args.edf_dir, check_reference=args.check_pyriemann)
            payload = json.dumps(report, separators=(",", ":"), allow_nan=False)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as file:
                file.write(payload + "\n")
            results = {
                name: task["predictions"] for name, task in report["tasks"].items()
            }
        else:
            report = json.loads(args.report.read_text(encoding="utf-8"))
            results = replay(report, check_reference=args.check_pyriemann)
    except (OSError, ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
        parser.error(str(exc))
    show_results(results)
    if args.check_pyriemann:
        print("pyRiemann agrees on each task’s centroids, distances and labels.")


if __name__ == "__main__":
    main()
