"""Exercise the comparison with the frozen and spatial evidence in the repo."""

import copy

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from src import compare as c

STUDY = c.read(c.STUDY / "report.json")
COVARIANCE = c.read(c.STUDY / "covariance.json")
SAVED = c.read(c.STUDY / "comparison.json")


def test_refit_and_pair_every_prediction():
    rebuilt = c.evaluate(STUDY, COVARIANCE)
    c.verify(rebuilt, SAVED)
    models = rebuilt["models"]
    for model in models.values():
        inferred = np.array(model["margins"]) > 0
        expected = c.TARGET
        assert model["correct"] == np.sum(inferred == expected)
        assert model["both"] == sum(
            np.all(pair) for pair in (inferred == expected).reshape(36, 2)
        )
        assert (
            model["fixed"] - model["lost"]
            == model["correct"] - models["original"]["correct"]
        )
        assert confusion_matrix(expected, inferred).tolist() == model["matrix"]
        assert f1_score(expected, inferred, average="macro") == pytest.approx(
            model["macro_f1"]
        )
        assert model["interval"][0] <= model["delta"] <= model["interval"][1]
        if "terms" in model:
            np.testing.assert_allclose(
                np.sum(model["terms"], axis=(1, 2)) + model["intercepts"],
                model["margins"],
                atol=1e-8,
            )
    assert not any(models[k]["exploratory"] for k in c.NAMES)
    assert all(models[k]["exploratory"] for k in c.EXPLORATORY)


def test_swap_within_a_person_preserves_both_labels():
    y = c.assignments(999)
    assert y.shape == (999, 72)
    assert (y[:, ::2] + y[:, 1::2] == 1).all()
    assert np.unique(y, axis=0).shape[0] > 990
    hits = c.negative_control(c.features(STUDY), repeats=3)
    np.testing.assert_array_equal(hits, SAVED["control"]["correct"][:3])


def test_one_test_recording_cannot_change_the_other():
    x = c.features(STUDY)
    original = c.electrode_model(x)
    x[0] += 1e4
    perturbed = c.electrode_model(x)
    for before, after in zip(original, perturbed, strict=True):
        np.testing.assert_array_equal(before[1], after[1])


def test_gain_changes_only_the_absolute_representation():
    altered = copy.deepcopy(STUDY)
    for power in altered["predictions"][0]["band_power"].values():
        power[3] *= 100
    assert not np.allclose(c.features(STUDY), c.features(altered))
    np.testing.assert_allclose(
        c.features(STUDY, shape=True), c.features(altered, shape=True), atol=1e-12
    )


def test_only_predeclared_voters_contribute():
    scores = {key: np.array(m["margins"]) for key, m in SAVED["models"].items()}
    expected = scores["vote"]
    for key in scores.keys() - set(c.VOTERS):
        scores[key] = np.full(72, 1e5)
    np.testing.assert_array_equal(expected, c.voting(scores))
    scores = {key: np.array([0, 1.0, -0.1]) for key in c.VOTERS}
    np.testing.assert_array_equal(c.voting(scores), [-3, 3, -3])


def test_rejects_unmatched_and_mislabeled_rows():
    rows = copy.deepcopy(COVARIANCE["predictions"])
    rows[0]["margin"] *= -1
    with pytest.raises(ValueError, match="contradicts"):
        c.load_margins(rows)
    with pytest.raises(ValueError, match="order"):
        c.load_margins(rows[::-1])
    with pytest.raises(ValueError, match="two"):
        c.load_margins(rows[:-2])


def test_covariance_diagnostics_separate_scale_and_shape():
    from src.covariance import unpack

    x = unpack(COVARIANCE["minute_covariances"])
    a, b = c.perturbations(x), c.perturbations(x * 4.5)
    np.testing.assert_allclose(a["normalized"], b["normalized"])
    np.testing.assert_allclose(a["normalized"].trace(axis1=-1, axis2=-2), 1)
    np.testing.assert_allclose(a["scale"] * 4.5, b["scale"])
    np.testing.assert_allclose(
        a["diagonal"].diagonal(axis1=-1, axis2=-2), x.diagonal(axis1=-1, axis2=-2)
    )
    np.testing.assert_allclose(np.linalg.eigvalsh(a["spectrum"]), np.linalg.eigvalsh(x))
