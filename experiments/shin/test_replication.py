"""Offline replication checks. No network, raw participants or Zarr in CI."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.shin import run
from experiments.shin.fetch import CHECKS, IDS, SESSIONS, prefix


def markers():
    return [
        {
            "sample": i * 4000,
            "onset": i * 20,
            "duration": 10,
            "trial_type": run.LABELS[i % 2],
            "value": i % 2 + 1,
        }
        for i in range(20)
    ]


def test_markers_only_use_the_marked_ten_seconds():
    records = markers()
    trials = run.events(records, 80000)
    assert trials[1] == (1, slice(4000, 6000))
    assert trials[-1] == (1, slice(76000, 78000))
    with pytest.raises(ValueError):
        run.events(records, 77999)
    with pytest.raises(ValueError):
        run.events(records[:-1], 80000)
    for field, value in [
        ("sample", 0),
        ("value", 1),
        ("duration", 9),
        ("onset", 21),
        ("trial_type", "imagery"),
    ]:
        bad = markers()
        bad[1][field] = value
        with pytest.raises(ValueError):
            run.events(bad, 80000)


def test_external_fold_excludes_every_trial_and_both_class_means():
    rng = np.random.default_rng(17)
    powers = rng.standard_normal((5, 2, 4, 5))
    x = rng.standard_normal((5, 2, 4, 3, 3))
    cov = x @ x.swapaxes(-1, -2) + np.eye(3)
    original = run.fit(powers, cov)
    powers[2, 0] += 2
    cov[2, 0] += np.diag([9.0, 2.0, 3.0])
    edited = run.fit(powers, cov)
    for name in original:
        np.testing.assert_allclose(edited[name][2, 1], original[name][2, 1])
        assert not np.allclose(edited[name][2, 0], original[name][2, 0])
    gains = rng.uniform(0.3, 2, size=cov.shape[:3] + (1, 1))
    scaled = run.fit(powers, cov * gains)
    np.testing.assert_allclose(edited["normalized"], scaled["normalized"], atol=1e-8)
    assert not np.allclose(edited["full"], scaled["full"])


def test_all_sessions_and_published_participant_counts():
    assert set(json.loads(CHECKS.read_text())) == {
        prefix(i, s) for i in IDS for s in SESSIONS
    }
    report = json.loads(Path(__file__).with_name("results.json").read_text())
    summary = run.summarize(report["counts"])
    assert summary == report["summary"]
    assert summary["normalized_minus_full"] == pytest.approx(-19 / 1740)
    assert summary["improved"] + summary["unchanged"] + summary["worse"] == 29
    report["counts"]["bands"][0][0] = 31
    with pytest.raises(ValueError):
        run.summarize(report["counts"])


def test_alignment_uses_only_the_earlier_session():
    rng = np.random.default_rng(45)
    x = rng.normal(size=(60, 5, 5))
    cov = x @ x.swapaxes(-1, -2) + np.eye(5)
    past = cov[:20]
    later = cov[20:]
    np.testing.assert_allclose(
        run.align(past, past).mean(axis=0), np.eye(5), atol=1e-10
    )
    reference = run.align(past, later)
    np.testing.assert_allclose(run.align(past[::-1], later), reference, atol=1e-10)
    later[0] *= 100
    np.testing.assert_allclose(run.align(past, later)[1:], reference[1:])
    with pytest.raises(ValueError):
        run.align(np.zeros_like(past), later)


def test_calibration_counts_use_only_later_sessions():
    report = json.loads(Path(__file__).with_name("results.json").read_text())
    arms = report["calibration"]
    for name, total, constant in [("unmodified", 628, 14), ("aligned", 665, 3)]:
        x = np.array(arms[name])
        assert x.shape == (29, 2)
        assert x.min() >= 0 and x.max() <= 20
        assert x.sum() == total
        assert (np.abs(x[:, 0] - x[:, 1]) == 20).sum() == constant
    differences = (np.array(arms["aligned"]) - np.array(arms["unmodified"])).sum(axis=1)
    sample = np.random.default_rng(42).choice(differences / 40, size=(10000, 29))
    interval = np.quantile(sample.mean(axis=1), [0.025, 0.975])
    np.testing.assert_allclose(interval, [-4 / 1160, 80 / 1160])
