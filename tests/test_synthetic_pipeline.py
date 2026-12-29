"""Contract checks on the generated experiment and the subject split."""

import csv
import io

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.data_processing.synthetic_generator import SyntheticEEGGenerator
from src.experiment import run_experiment
from src.feature_extraction.brainwave_features import BANDS, band_powers, spectrum
from src.models.classifier import MentalStateClassifier, paired_split


@pytest.fixture(scope="module")
def experiment():
    return run_experiment()


def test_seeded_experiment_is_reproducible(experiment):
    again = run_experiment()
    assert experiment.report_json() == again.report_json()
    assert experiment.predictions_csv() == again.predictions_csv()
    other = run_experiment(seed=7)
    assert experiment.report["test_subjects"] != other.report["test_subjects"]


def test_grouped_test_rows_and_measured_metrics(experiment):
    report = experiment.report
    train, test = map(set, (report["train_subjects"], report["test_subjects"]))
    assert len(train) == 36 and len(test) == 12 and not train & test
    assert set(experiment.signals) == test
    rows = list(csv.DictReader(io.StringIO(experiment.predictions_csv())))
    assert len(rows) == 24
    assert {(r["subject_id"], r["condition"]) for r in rows} == {
        (s, label) for s in test for label in report["labels"]
    }
    for key, metrics in (
        ("prediction", report["metrics"]),
        ("baseline", report["baseline_metrics"]),
    ):
        counts = np.zeros((2, 2), int)
        for row in rows:
            counts[
                report["labels"].index(row["condition"]),
                report["labels"].index(row[key]),
            ] += 1
        assert metrics["confusion_matrix"] == counts.tolist()
        assert metrics["accuracy"] == np.trace(counts) / len(rows)
        f1 = 2 * np.diag(counts) / (counts.sum(axis=1) + counts.sum(axis=0))
        assert metrics["macro_f1"] == pytest.approx(f1.mean())
    assert report["baseline_metrics"]["accuracy"] == 0.5
    assert report["metrics"]["accuracy"] > report["baseline_metrics"]["accuracy"]


def test_explanations_reconstruct_every_score(experiment):
    report = experiment.report
    model = report["logistic"]
    assert report["feature_names"] == list(BANDS)
    for row in report["predictions"]:
        signal = experiment.signals[row["subject_id"]][row["condition"]]
        powers = band_powers(*spectrum(signal, report["sample_rate_hz"]))
        actual = np.array([powers[name].mean() for name in BANDS])
        np.testing.assert_allclose(actual, list(row["power"].values()))
        standardized = (np.log10(actual) - model["mean_log10_power"]) / model[
            "scale_log10_power"
        ]
        contributions = standardized * model["coefficients"]
        np.testing.assert_allclose(contributions, list(row["contributions"].values()))
        score = expit(model["intercept"] + contributions.sum())
        assert row["task_score"] == pytest.approx(score)
        assert row["prediction"] == report["labels"][int(score > 0.5)]


def test_null_effect_is_label_independent():
    # With the same random draws, labels have no influence under the null.
    def make(condition, effect):
        return SyntheticEEGGenerator(effect=effect).generate_eeg(condition, 8)[0]

    np.testing.assert_array_equal(make("baseline", "none"), make("arithmetic", "none"))
    assert not np.array_equal(make("baseline", "strong"), make("arithmetic", "strong"))
    assert (
        run_experiment(effect="none").report["test_subjects"]
        == run_experiment(effect="strong").report["test_subjects"]
    )


@pytest.mark.parametrize("model", MentalStateClassifier.MODEL_TYPES)
def test_estimators_use_the_same_pairs(model, experiment):
    report = run_experiment(model_type=model).report
    assert report["test_subjects"] == experiment.report["test_subjects"]
    for row in report["predictions"]:
        assert row["prediction"] in report["labels"]
        assert (
            "contributions" in row
            if model == "logistic"
            else "contributions" not in row
        )
        if model == "svm":
            assert row["task_score"] is None


@pytest.mark.parametrize(
    "labels,groups",
    [
        ([0], ["a"]),
        ([0, 1] * 3, np.repeat(list("abc"), 2)),
        ([1] * 8, np.repeat(list("abcd"), 2)),
        ([1, 0] * 4, None),
        ([1, 0] * 4, np.repeat(list("abc"), 2)),
        ([0, 2] * 4, np.repeat(list("abcd"), 2)),
        ([0, 1] * 4, list("aabbbccd")),
        ([0, 1] * 4, [1, 1, 2, 2, 3, 3, 4, None]),
    ],
)
def test_no_invalid_group_fallback(labels, groups):
    with pytest.raises(ValueError):
        paired_split(np.asarray(labels), groups, 42, 0.25)


def test_cannot_train_with_one_label_or_metadata():
    classifier = MentalStateClassifier()
    with pytest.raises(ValueError, match="both binary labels"):
        classifier.fit(pd.DataFrame({"beta": [1, 2]}), [0, 0])
    with pytest.raises(ValueError, match="Exclude"):
        classifier.fit(pd.DataFrame({"subject_id": [1, 2]}), [0, 1])


def test_nonoverlapping_band_boundaries():
    freqs = np.arange(0, 50, 0.5)
    density = np.zeros((1, len(freqs)))
    density[0, np.isin(freqs, [0.5, 4, 8, 13, 30, 45])] = 2
    powers = band_powers(freqs, density)
    assert all(val[0] == 1 for val in powers.values())


@pytest.mark.parametrize(
    "data, rate",
    [
        (np.zeros(256), 128),
        (np.zeros((1, 255)), 128),
        (np.full((1, 256), np.nan), 128),
        (np.ones((1, 200)), 90),
        (np.zeros((0, 256)), 128),
    ],
)
def test_invalid_spectrum_inputs(data, rate):
    with pytest.raises(ValueError):
        spectrum(data, rate)


def test_reject_ambiguous_rows():
    features = pd.DataFrame({"alpha": range(9)})
    labels = [0, 1] * 4
    groups = ["a", "a", "b", "b", "c", "c", "", ""]
    model = MentalStateClassifier()
    with pytest.raises(ValueError, match="per feature row"):
        model.train_and_evaluate(features, labels, groups=groups)
    with pytest.raises(ValueError, match="nonempty group"):
        model.train_and_evaluate(features.iloc[:8], labels, groups=groups)
