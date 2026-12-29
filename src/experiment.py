"""One measurement, split and reporting path for the CLI and local dashboard."""

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.synthetic_generator import CONDITIONS, SyntheticEEGGenerator
from src.feature_extraction.brainwave_features import BANDS, band_powers, spectrum
from src.models.classifier import MentalStateClassifier

DURATION = 8
DEFAULT_SEED = 42
DEFAULT_SUBJECTS = 48


@dataclass
class Experiment:
    report: dict
    signals: dict

    def predictions_csv(self):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(
            [
                "subject_id",
                "condition",
                "prediction",
                "baseline",
                "task_score",
                *(f"{name}_uV2" for name in BANDS),
            ]
        )
        for row in self.report["predictions"]:
            writer.writerow(
                [
                    row["subject_id"],
                    row["condition"],
                    row["prediction"],
                    self.report["baseline_label"],
                    row["task_score"],
                    *(row["power"][name] for name in BANDS),
                ]
            )
        return stream.getvalue()

    def report_json(self):
        return json.dumps(self.report, indent=2, allow_nan=False) + "\n"

    def save(self, output):
        output = Path(output)
        output.mkdir(exist_ok=True, parents=True)
        (output / "report.json").write_text(self.report_json(), encoding="utf-8")
        (output / "predictions.csv").write_text(
            self.predictions_csv(), encoding="utf-8", newline=""
        )


def _generated_pairs(seed, subjects, effect):
    if not 4 <= subjects <= 1000:
        raise ValueError("Choose between 4 and 1000 simulated subjects.")
    generator = SyntheticEEGGenerator(random_state=seed, effect=effect)
    for index in range(1, subjects + 1):
        for condition, signals in generator.generate_pair(DURATION).items():
            yield (
                f"{index:02d}",
                condition,
                generator.sfreq,
                generator.CHANNEL_NAMES,
                signals,
            )


def _edf_pairs(directory, layout):
    from src.data_processing.data_loader import EEGDataLoader

    loader = EEGDataLoader(directory, layout)
    for subject in loader.subjects:
        for condition in CONDITIONS:
            with loader.load_raw_data(subject, condition) as raw:
                raw.pick("eeg")
                rate = raw.info["sfreq"]
                count = round(rate * DURATION)
                if raw.n_times < count:
                    raise ValueError(
                        f"Each EDF must contain at least {DURATION} seconds."
                    )
                yield subject, condition, rate, raw.ch_names, raw.get_data(stop=count)


def run_experiment(
    *,
    seed=DEFAULT_SEED,
    subjects=DEFAULT_SUBJECTS,
    effect="standard",
    model_type="logistic",
    edf_dir=None,
    layout=None,
    retain_signals=True,
):
    """Fit once and score the held-out pairs. Only generated traces can reach the UI."""
    synthetic = edf_dir is None
    if not synthetic and layout is None:
        raise ValueError("Choose an EDF layout explicitly.")
    records = (
        _generated_pairs(seed, subjects, effect)
        if synthetic
        else _edf_pairs(edf_dir, layout)
    )
    groups, labels, features = [], [], []
    signals = {}
    schema = None
    for subject, condition, rate, channels, values in records:
        if schema is None:
            schema = (rate, list(channels))
        elif schema != (rate, list(channels)):
            raise ValueError(
                "Every recording must have the same sampling rate and EEG channel order."
            )
        if np.any(np.ptp(values, axis=1) == 0):
            raise ValueError(f"Constant channel for subject {subject}, {condition}.")
        powers = band_powers(*spectrum(values, rate))
        features.append([power.mean() for power in powers.values()])
        groups.append(subject)
        labels.append(CONDITIONS.index(condition))
        if synthetic and retain_signals:
            signals.setdefault(subject, {})[condition] = values

    if not groups:
        raise ValueError("No paired EDF recordings found.")
    power = np.asarray(features)
    if not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError("Expected finite, positive power in every band.")
    X = pd.DataFrame(np.log10(power), columns=list(BANDS))
    classifier = MentalStateClassifier(model_type, seed)
    metrics = classifier.train_and_evaluate(X, labels, groups=groups)
    train, test = classifier.train_indices_, classifier.test_indices_
    held_out = X.iloc[test]
    predictions = classifier.predict(held_out)
    scores = (
        classifier.predict_proba(held_out)[:, 1].tolist()
        if hasattr(classifier.pipeline, "predict_proba")
        else [None] * len(test)
    )
    test_ids = sorted({groups[i] for i in test}, key=int)
    report = {
        "source": "synthetic" if synthetic else "local-edf",
        "layout": layout if not synthetic else None,
        "seed": seed,
        "effect": effect if synthetic else None,
        "model_type": model_type,
        "feature_names": list(BANDS),
        "bands_hz": BANDS,
        "labels": CONDITIONS,
        "channels": schema[1],
        "duration_seconds": DURATION,
        "sample_rate_hz": schema[0],
        "train_subjects": sorted({groups[i] for i in train}, key=int),
        "test_subjects": test_ids,
        "metrics": metrics,
        "baseline_label": CONDITIONS[classifier.baseline_[0]],
        "baseline_metrics": classifier.baseline_metrics_,
        "predictions": [],
    }
    if model_type == "logistic":
        scaler, model = classifier.pipeline["scaler"], classifier.pipeline["classifier"]
        contributions = scaler.transform(held_out) * model.coef_[0]
        report["logistic"] = {
            "intercept": float(model.intercept_[0]),
            "coefficients": model.coef_[0].tolist(),
            "mean_log10_power": scaler.mean_.tolist(),
            "scale_log10_power": scaler.scale_.tolist(),
        }

    for j, i in enumerate(test):
        row = {
            "subject_id": groups[i],
            "condition": CONDITIONS[labels[i]],
            "prediction": CONDITIONS[predictions[j]],
            "task_score": scores[j],
            "power": dict(zip(BANDS, power[i].tolist())),
        }
        if model_type == "logistic":
            row["contributions"] = dict(zip(BANDS, contributions[j].tolist()))
        report["predictions"].append(row)

    return Experiment(
        report, {key: signals[key] for key in test_ids} if signals else {}
    )
