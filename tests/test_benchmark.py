"""Fast smoke test for the repeated synthetic experiment."""

import csv
from types import SimpleNamespace

import pytest

from src import benchmark


def test_same_seed_compares_all_effects():
    results = list(benchmark.trials([7, 8], subjects=8))
    assert len(results) == 6
    for seed in (7, 8):
        rows = [row for row in results if row["seed"] == seed]
        assert [row["effect"] for row in rows] == ["none", "standard", "strong"]
        for row in rows:
            assert row["test_subjects"] == 2
            assert row["baseline_accuracy"] == 0.5
            assert 0 <= row["accuracy"] <= 1


def test_detects_incomparable_subject_splits(monkeypatch):
    def experiment(*, effect, **_):
        return SimpleNamespace(
            report={
                "test_subjects": ["01", "02" if effect == "none" else "03"],
                "metrics": {"accuracy": 0.5, "macro_f1": 0.5},
                "baseline_metrics": {"accuracy": 0.5},
            }
        )

    monkeypatch.setattr(benchmark, "run_experiment", experiment)
    with pytest.raises(ValueError, match="Subject split"):
        list(benchmark.trials([42]))


def test_export_keeps_unrounded_scores(tmp_path):
    output = tmp_path / "seeds.csv"
    benchmark.main(["--seeds", "1", "--csv", str(output)])
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    expected = list(benchmark.trials([0]))
    for row, trial in zip(rows, expected, strict=True):
        assert row["effect"] == trial["effect"]
        assert float(row["accuracy"]) == trial["accuracy"]
