"""Rebuild the fixed EEGMat 1.0.0 leave-one-participant-out study.

All paths must match the repository's pinned EDF digests before any recording
is opened with MNE. No model files or demographic tables are inputs.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import mne
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_extraction.brainwave_features import BANDS, band_powers, spectrum
from src.models.classifier import metrics

MANIFEST = Path(__file__).resolve().parents[1] / "study" / "SHA256SUMS.txt"
SUBJECTS = tuple(f"{index:02d}" for index in range(36))
CONDITIONS = ("baseline", "arithmetic")
CHANNELS = (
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
)
SFREQ = 500
DURATION = 60
FREQUENCIES = np.arange(0.5, 45.5, 0.5)
BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 42


def verified_paths(edf_dir):
    """Return (public ID, condition, path) triples in canonical order."""
    directory = Path(edf_dir)
    entries = [
        (subject, condition, directory / f"Subject{subject}_{index}.edf")
        for subject in SUBJECTS
        for index, condition in enumerate(CONDITIONS, start=1)
    ]
    names = {path.name for _, _, path in entries}
    digests = {}
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if name in digests or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(
                "Malformed or duplicate entry in the EDF checksum manifest."
            )
        digests[name] = digest
    if set(digests) != names:
        raise ValueError(
            "The manifest must cover exactly the 72 EEGMat 1.0.0 EDF files."
        )
    actual = {p.name for p in directory.iterdir() if p.suffix.lower() == ".edf"}
    if missing := names - actual:
        raise ValueError(
            f"Missing {len(missing)} EEGMat file(s), including {min(missing)}."
        )
    if actual - names:
        raise ValueError(
            "Unexpected EDF files. Use a dedicated EEGMat 1.0.0 directory."
        )
    for _, _, path in entries:
        if not path.is_file():
            raise ValueError(f"Expected a regular file for {path.name}.")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != digests[path.name]:
            raise ValueError(f"SHA-256 mismatch for {path.name}.")
    return entries


def scalp_indices(names):
    """Select the 19 named sites, even if the reader strips the EEG type prefix."""
    positions = {}
    for index, name in enumerate(names):
        key = re.sub(r"^eeg\s+", "", name.strip().casefold()).strip()
        positions.setdefault(key, []).append(index)
    indices = []
    for channel in CHANNELS:
        matches = positions.get(channel.casefold(), [])
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one scalp channel named {channel}.")
        indices.append(matches[0])
    return indices


def read_minute(path):
    """Read a matched first minute in volts, in CHANNELS order."""
    with mne.io.read_raw_edf(path, preload=False, verbose=False) as raw:
        if raw.info["sfreq"] != SFREQ or raw.n_times < DURATION * SFREQ:
            raise ValueError("Each file must contain at least 60 seconds at 500 Hz.")
        values = raw.get_data(
            picks=scalp_indices(raw.ch_names), start=0, stop=DURATION * SFREQ
        )
    if not np.isfinite(values).all() or np.any(np.ptp(values, axis=1) == 0):
        raise ValueError("Found a non-finite or constant EEG channel.")
    return values


def means(powers):
    return {name: float(array.mean()) for name, array in powers.items()}


def measure(values):
    """Compute predictors once per minute. Ten-second summaries are display only."""
    if values.shape != (len(CHANNELS), DURATION * SFREQ):
        raise ValueError("Expected one minute from all 19 scalp channels.")
    frequencies, density = spectrum(values, SFREQ)
    powers = band_powers(frequencies, density)
    averages = means(powers)
    selected = (frequencies >= FREQUENCIES[0]) & (frequencies <= FREQUENCIES[-1])
    return {
        "power": averages,
        "band_power": {name: array.tolist() for name, array in powers.items()},
        "mean_psd": density[:, selected].mean(axis=0).tolist(),
        "windows": [
            means(band_powers(*spectrum(chunk, SFREQ)))
            for chunk in np.split(values, DURATION // 10, axis=1)
        ],
    }


def fit_fold(features, labels, test):
    """Fit preprocessing, classifier and majority rule only on the other participants."""
    train = ~test
    scaler, classifier = StandardScaler(), LogisticRegression()
    pipeline = make_pipeline(scaler, classifier)
    pipeline.fit(features[train], labels[train])
    dummy = DummyClassifier(strategy="most_frequent").fit(
        features[train], labels[train]
    )
    params = {
        "mean_log10_power": scaler.mean_.tolist(),
        "scale_log10_power": scaler.scale_.tolist(),
        "coefficients": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
    }
    held_out = features[test]
    return (
        params,
        pipeline.predict(held_out),
        pipeline.predict_proba(held_out)[:, 1],
        scaler.transform(held_out) * classifier.coef_[0],
        dummy.predict(held_out),
    )


def paired_summary(correct, scores):
    """Descriptive participant bootstrap over fixed paired predictions, without refitting."""
    counts = correct.sum(axis=1)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    replicates = rng.choice(
        counts / 2, size=(BOOTSTRAP_REPEATS, len(counts)), replace=True
    )
    interval = np.quantile(replicates.mean(axis=1), [0.025, 0.975])
    return {
        "both": int((counts == 2).sum()),
        "one": int((counts == 1).sum()),
        "neither": int((counts == 0).sum()),
        "ordered": int((scores[:, 1] > scores[:, 0]).sum()),
        "tied": int((scores[:, 1] == scores[:, 0]).sum()),
    }, interval.tolist()


def evaluate(records):
    """Pool one prediction per recording, with both rows held out together."""
    expected = [
        (subject, condition) for subject in SUBJECTS for condition in CONDITIONS
    ]
    if [(r["subject_id"], r["condition"]) for r in records] != expected:
        raise ValueError(
            "Expected one complete pair per participant in canonical order."
        )
    groups = np.array([r["subject_id"] for r in records])
    labels = np.array([CONDITIONS.index(r["condition"]) for r in records])
    powers = np.asarray([[r["power"][name] for name in BANDS] for r in records])
    if not np.isfinite(powers).all() or np.any(powers <= 0):
        raise ValueError("Every band power must be finite and positive.")
    features = np.log10(powers)
    predictions = np.empty_like(labels)
    baseline = np.empty_like(labels)
    scores = np.empty(len(labels))
    contributions = np.empty_like(features)
    folds = {}
    for subject in SUBJECTS:
        test = groups == subject
        (
            folds[subject],
            predictions[test],
            scores[test],
            contributions[test],
            baseline[test],
        ) = fit_fold(features, labels, test)

    pairs, interval = paired_summary(
        (predictions == labels).reshape(-1, 2), scores.reshape(-1, 2)
    )
    return {
        "source": "EEGMat 1.0.0",
        "attribution": (
            "Contains information from EEG During Mental Arithmetic Tasks 1.0.0 "
            "(Zyma et al., https://physionet.org/content/eegmat/1.0.0/), made available "
            "under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/)."
        ),
        "labels": CONDITIONS,
        "channels": CHANNELS,
        "feature_names": list(BANDS),
        "bands_hz": BANDS,
        "sample_rate_hz": SFREQ,
        "duration_seconds": DURATION,
        "frequencies": FREQUENCIES.tolist(),
        "model_type": "logistic",
        "metrics": metrics(labels, predictions),
        "baseline_metrics": metrics(labels, baseline),
        "baseline_label": CONDITIONS[baseline[0]],
        "pairs": pairs,
        "accuracy_interval": interval,
        "folds": folds,
        "predictions": [
            {
                **row,
                "prediction": CONDITIONS[predictions[i]],
                "task_score": float(scores[i]),
                "contributions": dict(
                    zip(BANDS, contributions[i].tolist(), strict=True)
                ),
            }
            for i, row in enumerate(records)
        ],
    }


def run_study(edf_dir):
    records = []
    for subject, condition, path in verified_paths(edf_dir):
        records.append(
            {
                "subject_id": subject,
                "condition": condition,
                **measure(read_minute(path)),
            }
        )
    return evaluate(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf-dir", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=MANIFEST.with_name("report.json")
    )
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".json":
        parser.error("Choose a .json output file.")
    try:
        report = run_study(args.edf_dir)
        payload = json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(payload, encoding="utf-8", newline="\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Verified 72 EDF files · 36 held-out pairs · {args.output}")
    print(
        f"Accuracy {report['metrics']['accuracy']:.1%} · "
        f"majority {report['baseline_metrics']['accuracy']:.1%} · "
        f"macro F1 {report['metrics']['macro_f1']:.3f}"
    )


if __name__ == "__main__":
    main()
