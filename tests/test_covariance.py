"""Exercise the covariance protocol without EDFs or the optional reference package."""

import json

import numpy as np
import pytest
from scipy import linalg, signal
from sklearn.covariance import OAS

from src import covariance as mdm


def published():
    return json.loads(mdm.REPORT.read_text(encoding="utf-8"))


def test_filter_and_oas_are_local_to_each_two_second_window():
    t = np.arange(30_000) / 500
    # Duplicated channels would make an empirical covariance singular.
    x = np.tile(1e-6 * np.sin(2 * np.pi * 12 * t), (19, 1))
    x[0] = 1e-6 * np.sin(2 * np.pi * 100 * t)
    original = mdm.window_covariances(x)
    assert original.shape == (30, 19, 19)
    assert np.linalg.eigvalsh(original).min() > 0
    assert original[0, 0, 0] < original[0, 1, 1] / 10
    assert original[0, 1, 1] == pytest.approx(0.5, abs=0.05)  # 1 µV sine

    x[:, 1_000:2_000] *= 3
    changed = mdm.window_covariances(x)
    # Filtering across a boundary would affect neighboring windows.
    np.testing.assert_array_equal(original[[0, 2]], changed[[0, 2]])
    np.testing.assert_allclose(changed[1], 9 * original[1], atol=1e-12)
    sos = signal.butter(4, [4, 40], fs=500, btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, x[:, 1_000:2_000] * 1e6)
    np.testing.assert_allclose(changed[1], OAS().fit(filtered.T).covariance_)
    with pytest.raises(ValueError, match="one minute"):
        mdm.window_covariances(x[:, :-1])


def test_mean_and_distance_match_diagonal_and_noncommuting_solutions():
    matrices = [np.diag([1, 4]), np.diag([4, 16]), np.diag([16, 64])]
    np.testing.assert_allclose(mdm.riemannian_mean(matrices), matrices[1], atol=1e-8)
    assert mdm.distance(matrices[0], matrices[1]) == pytest.approx(
        np.sqrt(2) * np.log(4)
    )

    # For two SPD matrices the geometric midpoint G solves G A^{-1} G = B.
    a, b = np.array([[3, 1], [1, 2]]), np.array([[8, -2], [-2, 4]])
    g = mdm.riemannian_mean([a, b])
    np.testing.assert_allclose(g @ np.linalg.solve(a, g), b, atol=1e-8)
    change = np.array([[1, -3], [2, 1]])
    transformed = [change @ m @ change.T for m in (a, b)]
    np.testing.assert_allclose(mdm.riemannian_mean(transformed), change @ g @ change.T)
    assert mdm.distance(*transformed) == pytest.approx(mdm.distance(a, b))


@pytest.mark.parametrize(
    "malformed",
    [
        np.diag([-1, 2]),
        np.ones((2, 2)),
        np.diag([np.nan, 2]),
        np.array([[1, 1], [0, 2]]),
    ],
)
def test_invalid_covariance_cannot_be_silently_repaired(malformed):
    with pytest.raises(ValueError):
        mdm.riemannian_mean([malformed])


def test_fold_omits_both_minutes_and_satisfies_an_independent_mean_check():
    x = mdm.unpack(published()["minute_covariances"])
    held = 13
    centers = mdm.class_means(x, held)
    x[held] *= 100
    np.testing.assert_array_equal(mdm.class_means(x, held), centers)
    # Generalized eigenvectors are orthonormal in the center's metric.
    # This checks the zero mean-log condition without the fit's Cholesky code.
    for column, center in enumerate(centers):
        logs = []
        for i, pair in enumerate(x):
            if i != held:
                values, vectors = linalg.eigh(pair[column], center)
                logs.append((vectors * np.log(values)) @ vectors.T)
        assert np.linalg.norm(np.mean(logs, axis=0)) < 1e-8


def test_replay_refits_the_class_means_and_recovers_all_decisions():
    rows = mdm.replay(published())
    assert [(r["subject_id"], r["condition"]) for r in rows] == [
        (f"{i:02d}", c) for i in range(36) for c in ("baseline", "arithmetic")
    ]
    for row in rows:
        margin = row["distance_baseline"] - row["distance_arithmetic"]
        assert row["margin"] == pytest.approx(margin)
        assert row["prediction"] == ("arithmetic" if margin > 0 else "baseline")
    for label in ("baseline", "arithmetic"):
        assert sum(r["prediction"] == r["condition"] == label for r in rows) == 27


def test_ties_favor_baseline_and_inconsistent_report_is_rejected():
    report = published()
    triangle = np.eye(19)[np.triu_indices(19)].tolist()
    for pair in report["minute_covariances"].values():
        pair.update(baseline=triangle, arithmetic=triangle)
    tied = mdm.predict(report["minute_covariances"])
    assert all(r["margin"] == 0 and r["prediction"] == "baseline" for r in tied)
    report["predictions"] = tied
    tied[-1]["margin"] = 0.1
    with pytest.raises(ValueError, match="margin"):
        mdm.replay(report)
    report["minute_covariances"]["04"].pop("baseline")
    with pytest.raises(ValueError, match="Incomplete pair"):
        mdm.replay(report)


def test_existing_evidence_is_never_overwritten(tmp_path):
    target = tmp_path / "prior.json"
    target.write_text("prior evidence")
    with pytest.raises(SystemExit):
        mdm.main(["--edf-dir", str(tmp_path), "--output", str(target)])
    assert target.read_text() == "prior evidence"
