"""The four time diagnostics must use the same data in different pairings."""

import json

import numpy as np
import pytest

from src import timing


def published():
    return json.loads(timing.REPORT.read_text(encoding="utf-8"))


def test_half_boundaries_have_no_shared_window_or_filter_state():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(19, 15_000)) * 1e-6
    measured = timing.measure(np.concatenate([x, 2 * x], axis=1))
    assert len(measured["first"]) == 190
    np.testing.assert_allclose(
        measured["second"], np.array(measured["first"]) * 4, atol=1e-10
    )
    modified = timing.measure(np.concatenate([x, x[:, ::-1]], axis=1))
    np.testing.assert_allclose(modified["first"], measured["first"], atol=1e-12)
    assert not np.allclose(modified["second"], measured["second"])


def test_each_half_enters_one_condition_and_one_timing_task():
    halves = published()["half_covariances"]
    views = {
        name: (labels, inputs) for name, labels, inputs in timing.task_inputs(halves)
    }
    for subject, runs in halves.items():
        for condition, blocks in runs.items():
            for half, values in blocks.items():
                classes, by_condition = views[f"condition_{half}"]
                periods, by_time = views[f"timing_{condition}"]
                assert classes == ("baseline", "arithmetic")
                assert periods == ("first", "second")
                assert (
                    by_condition[subject][condition] == values == by_time[subject][half]
                )


def test_all_four_refits_reproduce_the_paired_decisions():
    results = timing.replay(published())
    # Class 0 correct, class 1 correct, both correct, second margin higher.
    expected = {
        "condition_first": (27, 27, 18, 31),
        "condition_second": (26, 29, 19, 30),
        "timing_baseline": (18, 19, 1, 23),
        "timing_arithmetic": (19, 21, 4, 34),
    }
    assert results.keys() == expected.keys()
    for name, rows in results.items():
        hits = np.array([r["prediction"] == r["condition"] for r in rows]).reshape(
            36, 2
        )
        margins = np.array([r["margin"] for r in rows]).reshape(36, 2)
        assert (
            *hits.sum(axis=0),
            hits.all(axis=1).sum(),
            (margins[:, 1] > margins[:, 0]).sum(),
        ) == expected[name]
    early = results["condition_first"]
    late = results["condition_second"]
    assert (
        sum(
            a["prediction"] != b["prediction"] for a, b in zip(early, late, strict=True)
        )
        == 5
    )


def test_replay_requires_all_four_tasks_and_all_144_matrices():
    report = published()
    report["tasks"].pop("timing_arithmetic")
    with pytest.raises(ValueError, match="four"):
        timing.replay(report)
    report = published()
    report["half_covariances"]["20"]["baseline"].pop("second")
    with pytest.raises(ValueError, match="both halves"):
        timing.replay(report)
    report = published()
    report["tasks"]["condition_first"]["labels"].reverse()
    with pytest.raises(ValueError, match="labels"):
        timing.replay(report)


def test_cli_protects_existing_report(tmp_path):
    prior = tmp_path / "prior.json"
    prior.write_text("previous", encoding="utf-8")
    with pytest.raises(SystemExit):
        timing.main(["--edf-dir", str(tmp_path), "--output", str(prior)])
    assert prior.read_text(encoding="utf-8") == "previous"
