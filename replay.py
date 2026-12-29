"""Replay the EEGMat study offline from saved spectral measurements.

This checker uses no project imports, saved estimator objects or third-party
packages. It checks consistency from the recorded powers forward. Reproducing
the spectra from EDFs and resampling the bootstrap interval are separate steps.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import NamedTuple

REPORT = Path(__file__).resolve().parent / "study" / "report.json"
SUBJECTS = tuple(f"{i:02d}" for i in range(36))
LABELS = ("baseline", "arithmetic")
BANDS = {
    "delta": [0.5, 4.0],
    "theta": [4.0, 8.0],
    "alpha": [8.0, 13.0],
    "beta": [13.0, 30.0],
    "gamma": [30.0, 45.0],
}
CHANNELS = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T3",
    "C3",
    "Cz",
    "C4",
    "T4",
    "T5",
    "P3",
    "Pz",
    "P4",
    "T6",
    "O1",
    "O2",
]
FREQUENCIES = [i / 2 for i in range(1, 91)]
# Keep a source notice with each exported row, even when a CSV is shared alone.
ATTRIBUTION = (
    "Contains information from EEG During Mental Arithmetic Tasks 1.0.0 "
    "(Zyma et al., https://physionet.org/content/eegmat/1.0.0/), made available "
    "under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/)."
)


class Fold(NamedTuple):
    means: list
    scales: list
    weights: list
    intercept: float
    gradient: float


def unique_object(items):
    """Catch duplicate fold IDs before the JSON decoder silently keeps the last."""
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def number(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return value


def vector(values, length, field, *, positive=False):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"{field} must contain {length} values")
    for i, value in enumerate(values):
        if number(value, f"{field}[{i}]") <= 0 and positive:
            raise ValueError(f"{field}[{i}] must be positive")
    return values


def check(actual, expected, field):
    """Float reductions may differ in the last few digits across libraries."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"{field} must contain {', '.join(expected)}")
        for name, item in expected.items():
            check(actual[name], item, f"{field}.{name}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{field} must contain {len(expected)} entries")
        for i, item in enumerate(expected):
            check(actual[i], item, f"{field}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(
            number(actual, field), expected, rel_tol=1e-9, abs_tol=1e-11
        ):
            raise ValueError(f"{field} differs from the replay value {expected:.10g}")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{field} must be {expected!r}")


def measurements(row, key):
    """Reconstruct each model input in µV² in two independent ways."""
    by_band = row.get("band_power")
    if not isinstance(by_band, dict) or by_band.keys() != BANDS.keys():
        raise ValueError(f"{key} needs channel power for each band")
    density = vector(
        row.get("mean_psd"), len(FREQUENCIES), f"{key} mean_psd", positive=True
    )
    windows = row.get("windows")
    if (
        not isinstance(windows, list)
        or len(windows) != 6
        or any(not isinstance(w, dict) or w.keys() != BANDS.keys() for w in windows)
    ):
        raise ValueError(f"{key} needs six windows with all five bands")

    power = {}
    for band, (low, high) in BANDS.items():
        channels = vector(
            by_band[band], len(CHANNELS), f"{key} {band} channels", positive=True
        )
        power[band] = statistics.fmean(channels)
        integral = 0.5 * math.fsum(
            p for hz, p in zip(FREQUENCIES, density) if low <= hz < high
        )
        check(integral, power[band], f"{key} {band} spectrum integral")
        # With 2 s segments and 1 s steps, each 10 s block covers nine of
        # 59 segments. The five boundary-crossing segments add nonnegative power.
        blocks = vector(
            [w[band] for w in windows], 6, f"{key} {band} windows", positive=True
        )
        if 9 * math.fsum(blocks) > 59 * power[band] * (1 + 1e-9):
            raise ValueError(f"{key} {band} windows exceed the whole-recording power")
    check(row.get("power"), power, f"{key} power")
    return list(power.values())


def sigmoid(value):
    e = math.exp(-abs(value))
    return (1 if value >= 0 else e) / (1 + e)


def standardize(values, means, scales):
    return [(x - m) / s for x, m, s in zip(values, means, scales)]


def verify_fold(subject, fold, features):
    """Recompute train-only scaling and test first-order optimality on 70 rows."""
    tag = f"fold {subject}"
    if not isinstance(fold, dict):
        raise TypeError(f"Expected parameters for {tag}")
    train = [
        (x, int(label == "arithmetic"))
        for (sid, label), x in features.items()
        if sid != subject
    ]
    columns = list(zip(*(x for x, _ in train)))
    means = [statistics.fmean(col) for col in columns]
    scales = [statistics.pstdev(col) or 1.0 for col in columns]
    check(fold.get("mean_log10_power"), means, f"{tag} training mean")
    check(fold.get("scale_log10_power"), scales, f"{tag} training scale")
    weights = vector(fold.get("coefficients"), len(BANDS), f"{tag} coefficients")
    intercept = number(fold.get("intercept"), f"{tag} intercept")

    # sklearn's C=1 objective is summed logistic loss plus ||weights||²/2.
    # The intercept is unpenalized. L-BFGS tests the mean gradient at tol=1e-4.
    gradient = [0.0, *weights]
    for values, y in train:
        z = standardize(values, means, scales)
        log_odds = intercept + math.fsum(a * b for a, b in zip(z, weights))
        residual = sigmoid(log_odds) - y
        for i, x in enumerate([1.0, *z]):
            gradient[i] += residual * x
    error = max(map(abs, gradient)) / len(train)
    if not math.isfinite(error) or error > 1e-4 + 1e-12:
        raise ValueError(
            f"{tag} logistic gradient {error:.3g} exceeds training tolerance"
        )
    return Fold(means, scales, weights, intercept, error)


def classify(row, powers, features, model):
    """Compute a flat recording-level audit row suitable for direct CSV export."""
    sid, label = row["subject_id"], row["condition"]
    key = f"{sid} {label}"
    z = standardize(features, model.means, model.scales)
    terms = [a * b for a, b in zip(z, model.weights)]
    log_odds = model.intercept + math.fsum(terms)
    score = sigmoid(log_odds)
    prediction = LABELS[int(log_odds > 0)]
    check(row.get("contributions"), dict(zip(BANDS, terms)), f"{key} contributions")
    check(row.get("task_score"), score, f"{key} task_score")
    check(row.get("prediction"), prediction, f"{key} prediction")
    result = {
        "subject_id": sid,
        "condition": label,
        "prediction": prediction,
        "correct": int(label == prediction),
        "task_score": score,
        "intercept": model.intercept,
        "log_odds": log_odds,
    }
    for i, band in enumerate(BANDS):
        result[f"{band}_uV2"] = powers[i]
        result[f"{band}_mean_log10"] = model.means[i]
        result[f"{band}_scale_log10"] = model.scales[i]
        result[f"{band}_z"] = z[i]
        result[f"{band}_weight"] = model.weights[i]
        result[f"{band}_contribution"] = terms[i]
    result["attribution"] = ATTRIBUTION
    return result


def metrics(rows, *, baseline=False):
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        predicted = 0 if baseline else LABELS.index(row["prediction"])
        matrix[LABELS.index(row["condition"])][predicted] += 1
    (tn, fp), (fn, tp) = matrix
    errors = fp + fn
    return {
        "confusion_matrix": matrix,
        "accuracy": (tn + tp) / len(rows),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "macro_f1": tn / (2 * tn + errors) + tp / (2 * tp + errors),
    }


def pair_counts(rows):
    pairs = dict.fromkeys(["both", "one", "neither", "ordered", "tied"], 0)
    for rest, task in zip(rows[::2], rows[1::2]):
        outcome = ("neither", "one", "both")[rest["correct"] + task["correct"]]
        pairs[outcome] += 1
        pairs["ordered"] += task["task_score"] > rest["task_score"]
        pairs["tied"] += task["task_score"] == rest["task_score"]
    return pairs


def replay(report):
    """Verify every fold before returning any predictions, even for --subject."""
    if not isinstance(report, dict):
        raise TypeError("Expected a JSON report object")
    protocol = {
        "source": "EEGMat 1.0.0",
        "channels": CHANNELS,
        "labels": list(LABELS),
        "bands_hz": BANDS,
        "feature_names": list(BANDS),
        "frequencies": FREQUENCIES,
        "sample_rate_hz": 500.0,
        "duration_seconds": 60.0,
        "model_type": "logistic",
        "baseline_label": "baseline",
    }
    for field, expected in protocol.items():
        check(report.get(field), expected, field)
    folds = report.get("folds")
    if not isinstance(folds, dict) or set(folds) != set(SUBJECTS):
        raise ValueError("Expected exactly one held-out fold for each subject 00–35")
    records = report.get("predictions")
    if not isinstance(records, list):
        raise TypeError("Expected a list of predictions")
    indexed = {}
    for i, row in enumerate(records):
        if (
            not isinstance(row, dict)
            or row.get("subject_id") not in SUBJECTS
            or row.get("condition") not in LABELS
        ):
            raise ValueError(f"Invalid subject or condition at predictions[{i}]")
        key = row["subject_id"], row["condition"]
        if key in indexed:
            raise ValueError(f"Duplicate recording {' '.join(key)}")
        indexed[key] = row

    powers, features = {}, {}
    for subject in SUBJECTS:
        for label in LABELS:
            key = subject, label
            if key not in indexed:
                raise ValueError(f"Missing recording {subject} {label}")
            powers[key] = measurements(indexed[key], f"{subject} {label}")
            features[key] = [math.log10(value) for value in powers[key]]

    rows, largest_gradient = [], 0.0
    for sid in SUBJECTS:
        model = verify_fold(sid, folds[sid], features)
        largest_gradient = max(largest_gradient, model.gradient)
        for label in LABELS:
            key = sid, label
            rows.append(classify(indexed[key], powers[key], features[key], model))

    scores, majority, pairs = (
        metrics(rows),
        metrics(rows, baseline=True),
        pair_counts(rows),
    )
    check(report.get("metrics"), scores, "metrics")
    check(report.get("baseline_metrics"), majority, "baseline_metrics")
    check(report.get("pairs"), pairs, "pairs")
    low, high = vector(report.get("accuracy_interval"), 2, "accuracy_interval")
    if not 0 <= low <= scores["accuracy"] <= high <= 1:
        raise ValueError("accuracy_interval must bracket accuracy within [0, 1]")
    return rows, scores, majority, pairs, largest_gradient


def show_pair(rows):
    print(f"\nSubject {rows[0]['subject_id']} held out · 35 other subjects in training")
    print(
        "Band      Weight   Baseline µV²       z    Term   Arithmetic µV²       z    Term"
    )
    for band in BANDS:
        print(f"{band:<7} {rows[0][f'{band}_weight']:7.3f}", end="")
        for row in rows:
            print(
                f" {row[f'{band}_uV2']:14.4f} {row[f'{band}_z']:7.3f} {row[f'{band}_contribution']:+7.3f}",
                end="",
            )
        print()
    print("z = (log10(power) − training mean) / training standard deviation.")
    print("Term = weight × z. Arithmetic score = sigmoid(intercept + sum of terms).")
    for row in rows:
        total = math.fsum(row[f"{band}_contribution"] for band in BANDS)
        outcome = "correct" if row["correct"] else "error"
        print(
            f"{row['condition']:<10}  {row['intercept']:+.4f} {total:+.4f} ≈ {row['log_odds']:+.4f}"
            f"  → {row['task_score']:6.2%}  → {row['prediction']} ({outcome})"
        )


def subject_id(value):
    if value not in SUBJECTS:
        raise argparse.ArgumentTypeError("choose a two-digit subject ID from 00 to 35")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Replay all EEGMat folds from saved measurements, offline."
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORT,
        metavar="FILE",
        help="default: study/report.json",
    )
    parser.add_argument(
        "--subject",
        type=subject_id,
        metavar="NN",
        help="show one pair (00–35) and limit CSV to it",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        metavar="FILE",
        help="write recording-level calculations to a new file",
    )
    args = parser.parse_args(argv)
    try:
        with args.report.open(encoding="utf-8") as file:
            report = json.load(file, object_pairs_hook=unique_object)
        rows, scores, majority, pairs, gradient = replay(report)
        selected = [
            row
            for row in rows
            if args.subject is None or row["subject_id"] == args.subject
        ]
        if args.csv:
            with args.csv.open("x", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(selected[0]))
                writer.writeheader()
                writer.writerows(selected)
    except FileExistsError:
        parser.exit(1, f"Refusing to overwrite {args.csv}. Choose a new filename.\n")
    except (OSError, TypeError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")

    print("EEGMat 1.0.0 · 36 held-out pairs · 72 recordings")
    print(
        f"Correct {sum(r['correct'] for r in rows)}/72 ({scores['accuracy']:.1%})"
        f"   Always baseline {majority['accuracy']:.1%}   Macro F1 {scores['macro_f1']:.3f}"
    )
    print(
        f"Arithmetic precision {scores['precision']:.3f}   Recall {scores['recall']:.3f}"
    )
    print("Actual / predicted    Baseline   Arithmetic")
    for label, (left, right) in zip(LABELS, scores["confusion_matrix"]):
        print(f"{label.title():<18} {left:>9} {right:>12}")
    print(
        f"Pairs correct   Both {pairs['both']}   One {pairs['one']}   Neither {pairs['neither']}"
    )
    print(
        f"Arithmetic scored higher in {pairs['ordered']}/36 pairs, with {pairs['tied']} ties."
    )
    print(
        f"Checked 36 training scalers and logistic gradients (largest {gradient:.3g})."
        "\nReconstructed 360 contributions and 72 scores from saved measurements."
    )
    print("Replay excludes EDF processing and bootstrap resampling.")
    if args.subject:
        show_pair(selected)
    if args.csv:
        print(f"Wrote {len(selected)} recordings to {args.csv}")


if __name__ == "__main__":
    main()
