"""Replay the probe and check the dual solution without PyTorch or EDFs."""

import json

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from experiments.cbramod.head import ROOT, ROWS, margins, replay


def test_replay_all_scores():
    rows = replay()
    assert len(rows) == ROWS
    assert sum(row["condition"] == row["prediction"] for row in rows) == 53


def test_dual_solver_matches_direct_training_with_a_fresh_scaler_per_fold():
    # A substantial translation makes an omitted centering step visible.
    rng = np.random.default_rng(327)
    features = rng.normal(size=(ROWS, 30)) + np.arange(30)
    labels = np.tile([-1, 1], ROWS // 2)
    result = margins(features @ features.T)
    for subject in range(ROWS // 2):
        held_out = np.arange(ROWS) // 2 == subject
        centered = features - features[~held_out].mean(axis=0)
        scaled = centered / np.sqrt((centered[~held_out] ** 2).sum(axis=1).mean())
        model = Ridge(alpha=1, fit_intercept=False)
        model.fit(scaled[~held_out], labels[~held_out])
        np.testing.assert_allclose(
            result[held_out], model.predict(scaled[held_out]), atol=1e-10
        )


def test_unseen_companion_recording_cannot_change_a_prediction():
    features = np.random.default_rng(3).normal(size=(ROWS, 20))
    original = margins(features @ features.T)
    features[1] *= 1_000_000
    changed = margins(features @ features.T)
    assert original[0] == changed[0]
    assert original[1] != changed[1]


def test_modified_evidence_and_modified_result_are_detected(tmp_path):
    gram = json.loads((ROOT / "gram.json").read_text())
    result = json.loads((ROOT / "result.json").read_text())
    evidence = tmp_path / "gram.json"
    summary = tmp_path / "result.json"
    summary.write_text(json.dumps(result))
    gram[0] *= 10
    evidence.write_text(json.dumps(gram))
    with pytest.raises(ValueError, match="mismatch"):
        replay(tmp_path)
    evidence.write_bytes((ROOT / "gram.json").read_bytes())
    result["predictions"][0]["margin"] += 0.001
    summary.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="mismatch"):
        replay(tmp_path)
