"""Refit the three planned models on the randomized Shin 2017 B trials."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.shin.fetch import IDS, SESSIONS, prefix, verify
from src.covariance import (
    class_means,
    distance,
    riemannian_mean,
    two_second_covariances,
)
from src.feature_extraction.brainwave_features import band_powers, spectrum

RATE = 200
SAMPLES = 10 * RATE
LABELS = ("rest", "subtraction")
CHANNELS = [
    "F7",
    "AFF5h",
    "F3",
    "AFp1",
    "AFp2",
    "AFF6h",
    "F4",
    "F8",
    "AFF1h",
    "AFF2h",
    "Cz",
    "Pz",
    "FCC5h",
    "FCC3h",
    "CCP5h",
    "CCP3h",
    "T7",
    "P7",
    "P3",
    "PPO1h",
    "POO1",
    "POO2",
    "PPO2h",
    "P4",
    "FCC4h",
    "FCC6h",
    "CCP4h",
    "CCP6h",
    "P8",
    "T8",
]


def events(records, length):
    last = 0
    trials = []
    for row in records:
        start = int(row["sample"])
        label = LABELS.index(row["trial_type"])
        if (
            int(row["value"]) != label + 1
            or float(row["duration"]) != 10
            or abs(float(row["onset"]) * RATE - start) > 0.51
            or start < last
            or start + SAMPLES > length
        ):
            raise ValueError(f"Invalid trial at {start}")
        last = start + SAMPLES
        trials.append((label, slice(start, last)))
    if len(trials) != 20 or sum(x for x, _ in trials) != 10:
        raise ValueError("Expected ten marked trials per class.")
    return trials


def read_session(folder):
    import zarr

    group = json.loads((folder / "channels.json").read_text())["attributes"]
    channels = group["channels"]
    data = zarr.open_array(folder / "signal", mode="r")
    meta = data.attrs
    if (
        data.shape != (len(CHANNELS), group["n_samples"])
        or meta["rate"] != RATE
        or not meta["usable_for_inference"]
        or meta["level"] != 0
        or [x["label"] for x in channels] != CHANNELS
        or any(x["unit"] != "µV" or x["row_index"] != i for i, x in enumerate(channels))
    ):
        raise ValueError(f"Unexpected signal metadata in {folder}")
    volts = (
        data[:] * np.array(meta["scale"])[:, None] + np.array(meta["offset"])[:, None]
    ) * 1e-6
    if not np.isfinite(volts).all():
        raise ValueError("Non-finite voltage")
    with (folder / "events.tsv").open() as f:
        markers = events(csv.DictReader(f, delimiter="\t"), volts.shape[1])
    for label, interval in markers:
        yield label, volts[:, interval]


def measurements(root):
    """Group by true class for storage only. Test trials are scored independently."""
    for person in IDS:
        print(f"Measuring participant {person}", flush=True)
        trials = [[], []]
        for session in SESSIONS:
            for label, trial in read_session(root / prefix(person, session)):
                power = band_powers(*spectrum(trial, RATE))
                features = np.log10([x.mean() for x in power.values()])
                covariance = riemannian_mean(two_second_covariances(trial, RATE))
                trials[label].append((features, covariance))
        yield tuple(
            np.array([[example[i] for example in group] for group in trials])
            for i in (0, 1)
        )


def fit(powers, matrices):
    """Inputs are participant × class × trial × feature (or matrix)."""
    n, classes, trials = powers.shape[:3]
    if classes != 2 or matrices.shape[:3] != (n, classes, trials):
        raise ValueError("Expected the same balanced pairs of trial groups.")
    unit = matrices / matrices.trace(axis1=-2, axis2=-1)[..., None, None]
    variants = {"full": matrices, "normalized": unit}
    scores = {name: spatial_scores(x) for name, x in variants.items()}
    scores["bands"] = np.empty((n, classes, trials))
    target = np.repeat([0, 1], trials)
    for i in range(n):
        regression = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
        train = np.delete(powers, i, axis=0).reshape(-1, powers.shape[-1])
        regression.fit(train, np.tile(target, n - 1))
        scores["bands"][i] = regression.decision_function(
            powers[i].reshape(2 * trials, -1)
        ).reshape(2, trials)
    return scores


def spatial_scores(x):
    # Only person-local summaries are cached. Both class summaries of the
    # test participant are removed before fitting each pair of centroids.
    means = np.array([[riemannian_mean(group) for group in pair] for pair in x])
    scores = np.empty(x.shape[:3])
    for i, pair in enumerate(x):
        rest, task = class_means(means, i)
        for j, group in enumerate(pair):
            scores[i, j] = [
                distance(trial, rest) - distance(trial, task) for trial in group
            ]
    return scores


def align(calibration, later):
    """Center later trials on one person's earlier, unlabeled training session."""
    values, vectors = np.linalg.eigh(calibration.mean(axis=0))
    if np.any(values <= 0):
        raise ValueError("Expected a positive definite calibration reference.")
    inverse = (vectors / np.sqrt(values)) @ vectors.T
    transformed = inverse @ later @ inverse
    return (transformed + transformed.swapaxes(-1, -2)) / 2


def calibration_check(matrices):
    # measurements() preserves session order in each class. Each session
    # has exactly ten trials per class, verified by events().
    previous = matrices[:, :, :10].reshape(len(matrices), 20, *matrices.shape[-2:])
    later = matrices[:, :, 10:]
    transformed = np.stack([align(c, x) for c, x in zip(previous, later, strict=True)])
    return correct_counts(
        {"unmodified": spatial_scores(later), "aligned": spatial_scores(transformed)},
        20,
    )


def summarize(counts):
    """One correct count per person and condition. Both classes have 30 trials."""
    per_person = {}
    models = {}
    for key in ("bands", "full", "normalized"):
        x = np.asarray(counts[key])
        if (
            x.shape != (29, 2)
            or x.dtype.kind not in "iu"
            or x.min() < 0
            or x.max() > 30
        ):
            raise ValueError("Expected correct counts per participant and class.")
        per_person[key] = x.sum(axis=1)
        models[key] = {
            "by_class": x.sum(axis=0).tolist(),
            "correct": int(x.sum()),
            "accuracy": float(x.sum() / 1740),
        }
    delta = per_person["normalized"] - per_person["full"]
    draws = np.random.default_rng(42).choice(delta / 60, size=(10_000, len(delta)))
    return {
        "models": models,
        "normalized_minus_full": float(delta.mean() / 60),
        "interval": np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist(),
        "improved": int((delta > 0).sum()),
        "unchanged": int((delta == 0).sum()),
        "worse": int((delta < 0).sum()),
    }


def correct_counts(scores, trials):
    counts = {}
    for name, values in scores.items():
        if values.shape != (29, 2, trials) or not np.isfinite(values).all():
            raise ValueError(f"Invalid margins from {name}")
        counts[name] = (
            ((values > 0) == np.array([False, True])[None, :, None])
            .sum(axis=2)
            .tolist()
        )
    return counts


def evaluate(root):
    verify(root)
    features, matrices = map(np.stack, zip(*measurements(root), strict=True))
    scores = fit(features, matrices)
    counts = correct_counts(scores, 30)
    return {
        "source": "Shin et al. 2017, Experiment B, https://doi.org/10.82901/nemar.nm000268",
        "labels": list(LABELS),
        "counts": counts,
        "summary": summarize(counts),
        "calibration": calibration_check(matrices),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output filename.")
    report = evaluate(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(report, out, allow_nan=False, indent=2)
        out.write("\n")
    print(report["summary"])
