"""Verify the pinned EEGMat protocol offline, without reading any local participant files."""

import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import pytest

from src import study

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "study" / "report.json"


@pytest.fixture(scope="module")
def report():
    return json.loads(REPORT.read_text(encoding="utf-8"))


def test_pinned_file_set_is_complete_and_unique():
    rows = [line.split() for line in study.MANIFEST.read_text().splitlines()]
    assert len({digest for digest, _ in rows}) == len(rows) == 72
    assert [name for _, name in rows] == [
        f"Subject{i:02d}_{j}.edf" for i in range(36) for j in (1, 2)
    ]


@pytest.fixture
def verified_input(tmp_path, monkeypatch):
    data = tmp_path / "edfs"
    data.mkdir()
    manifest = tmp_path / "pinned.txt"
    rows = []
    for i in range(36):
        for j in (1, 2):
            name = f"Subject{i:02d}_{j}.edf"
            content = name.encode("ascii")
            (data / name).write_bytes(content)
            rows.append(f"{hashlib.sha256(content).hexdigest()} {name}\n")
    manifest.write_text("".join(reversed(rows)), encoding="ascii")
    monkeypatch.setattr(study, "MANIFEST", manifest)
    return data


def test_verified_file_order_and_fail_closed_on_changed_source(
    verified_input, monkeypatch, tmp_path
):
    data = verified_input
    files = study.verified_paths(data)
    assert files[0] == ("00", "baseline", data / "Subject00_1.edf")
    assert files[-1] == ("35", "arithmetic", data / "Subject35_2.edf")
    # Even a matching manifest in the data directory cannot bless changed inputs.
    files[-1][2].write_bytes(b"changed")
    (data / "SHA256SUMS.txt").write_text(
        hashlib.sha256(b"changed").hexdigest() + " Subject35_2.edf\n"
    )
    monkeypatch.setattr(
        study, "read_minute", lambda _: pytest.fail("Parsed before full verification")
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch for Subject35_2"):
        study.run_study(data)
    output = tmp_path / "report.json"
    output.write_text("prior report")
    with pytest.raises(SystemExit):
        study.main(["--edf-dir", str(data), "--output", str(output)])
    assert output.read_text() == "prior report"


def test_ambiguous_or_missing_input_fails(verified_input):
    data = verified_input
    extra = data / "extra.EDF"
    extra.touch()
    with pytest.raises(ValueError, match="Unexpected"):
        study.verified_paths(data)
    extra.unlink()
    (data / "Subject01_1.edf").unlink()
    with pytest.raises(ValueError, match="Missing"):
        study.verified_paths(data)
    original = study.MANIFEST.read_text().splitlines()
    study.MANIFEST.write_text("\n".join(original[:-1]))
    with pytest.raises(ValueError, match="manifest must cover"):
        study.verified_paths(data)
    study.MANIFEST.write_text("\n".join(original + original[:1]))
    with pytest.raises(ValueError, match="duplicate"):
        study.verified_paths(data)


def test_named_channel_selection_and_exact_first_minute(monkeypatch):
    names = ["EEG A2-A1", "ECG ECG"] + [
        "EEG " + name for name in reversed(study.CHANNELS)
    ]
    raw = mne.io.RawArray(
        np.arange(21 * 31_000).reshape(21, 31_000),
        mne.create_info(names, study.SFREQ, ch_types="eeg"),
        verbose=False,
    )
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **kw: raw)
    expected = raw.get_data()[20:1:-1, :30_000]
    np.testing.assert_array_equal(study.read_minute("example.edf"), expected)
    assert study.scalp_indices([c.upper() for c in study.CHANNELS]) == list(range(19))
    for bad in [names[1:-1], names + ["fp1"]]:
        with pytest.raises(ValueError, match="Fp1"):
            study.scalp_indices(bad)


@pytest.mark.parametrize("rate,count", [(500, 29_999), (400, 30_000), (500, 30_000)])
def test_reject_short_wrong_rate_and_flat_channels(monkeypatch, rate, count):
    raw = mne.io.RawArray(
        np.zeros((19, count)),
        mne.create_info(list(study.CHANNELS), rate, "eeg"),
        verbose=False,
    )
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **kw: raw)
    with pytest.raises(ValueError, match="constant|500 Hz"):
        study.read_minute("test.edf")


def test_band_mean_precedes_log_and_independent_display_windows():
    # Pure 10 Hz, amplitudes 1...19 microvolts with twice the amplitude in the last 10s.
    seconds = np.arange(30_000) / 500
    amplitudes = np.arange(1, 20)
    signal = np.sin(2 * np.pi * 10 * seconds)[None, :] * amplitudes[:, None] * 1e-6
    signal[:, -5000:] *= 2
    row = study.measure(signal)
    expected = (amplitudes**2 / 2).mean()
    np.testing.assert_allclose(
        [w["alpha"] for w in row["windows"]], [expected] * 5 + [4 * expected]
    )
    assert row["power"]["alpha"] != pytest.approx(1.5 * expected)
    assert len(row["mean_psd"]) == 90
    assert np.argmax(row["mean_psd"]) == 19  # bins start at 0.5 Hz


def _measurements(report):
    return [
        {key: row[key] for key in ["subject_id", "condition", "power"]}
        for row in report["predictions"]
    ]


def test_reject_incomplete_duplicate_or_corrupt_feature_rows(report):
    measurements = _measurements(report)
    for malformed in (measurements[:-1], [measurements[1], *measurements[1:]]):
        with pytest.raises(ValueError, match="complete pair"):
            study.evaluate(malformed)
    for bad in [0, -1, float("nan")]:
        rows = _measurements(report)
        rows[0]["power"] = {**rows[0]["power"], "delta": bad}
        with pytest.raises(ValueError, match="positive"):
            study.evaluate(rows)


def test_replay_all_folds_from_published_measurements(report):
    replay = study.evaluate(_measurements(report))
    assert list(replay["folds"]) == [f"{i:02d}" for i in range(36)]
    assert replay["metrics"] == report["metrics"]
    assert replay["baseline_metrics"] == report["baseline_metrics"]
    assert replay["pairs"] == report["pairs"]
    assert replay["accuracy_interval"] == report["accuracy_interval"]
    # The default L-BFGS gradient tolerance is 1e-4. Allow small solver
    # differences across BLAS implementations, but require identical decisions.
    for subject, params in replay["folds"].items():
        for name, values in params.items():
            np.testing.assert_allclose(
                values, report["folds"][subject][name], atol=1e-4
            )
    for expected, actual in zip(
        report["predictions"], replay["predictions"], strict=True
    ):
        assert actual["prediction"] == expected["prediction"]
        assert actual["task_score"] == pytest.approx(expected["task_score"], abs=1e-4)
        assert actual["contributions"] == pytest.approx(
            expected["contributions"], abs=1e-4
        )


def test_both_unseen_rows_are_excluded_from_scaling_and_fit(report):
    rows = _measurements(report)
    original = study.evaluate(rows)
    for i in [0, 1]:
        rows[i]["power"] = {
            name: 1000 * value for name, value in rows[i]["power"].items()
        }
    changed = study.evaluate(rows)
    assert original["folds"]["00"] == changed["folds"]["00"]
    assert original["folds"]["01"] != changed["folds"]["01"]
    assert (
        original["predictions"][0]["task_score"]
        != changed["predictions"][0]["task_score"]
    )


def test_ranking_is_distinct_from_pair_classification_and_ties_are_excluded():
    scores = np.array([[0.3, 0.4], [0.8, 0.2], [0.9, 0.9], [0.1, 0.7]])
    correct = (scores > 0.5) == [False, True]
    summary, _ = study.paired_summary(correct, scores)
    assert summary == {"both": 1, "one": 2, "neither": 1, "ordered": 2, "tied": 1}
