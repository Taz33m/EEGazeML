"""Exercise the real entry points using generated inputs and temporary directories."""

import json
import subprocess
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

from src.api.app import app
from src.data_processing.data_loader import EEGDataLoader
from src.data_processing.preprocessor import EEGPreprocessor
from src.data_processing.synthetic_generator import SyntheticEEGGenerator
from src.experiment import run_experiment
from src.feature_extraction.brainwave_features import BrainwaveFeatureExtractor
from src.run_pipeline import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    return app.test_client()


def test_cli_api_and_reports_agree(tmp_path, client):
    result = subprocess.run(
        [sys.executable, str(ROOT / "src/run_pipeline.py"), "--output", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Simulated recordings only" in result.stdout
    report = client.get("/model-info").json
    assert report == json.loads((tmp_path / "report.json").read_text())
    assert (
        client.get("/predictions.csv").data
        == (tmp_path / "predictions.csv").read_bytes()
    )
    assert client.get("/report.json").data == (tmp_path / "report.json").read_bytes()
    assert {p.name for p in tmp_path.iterdir()} == {"report.json", "predictions.csv"}


@pytest.mark.parametrize("effect", ["none", "standard", "strong"])
def test_synthetic_prediction_and_spectrum(client, effect):
    suffix = f"?effect={effect}"
    report = client.get("/model-info" + suffix).json
    assert report["effect"] == effect
    assert report["source"] == "synthetic"
    assert (
        report["predictions"] == client.get("/report.json" + suffix).json["predictions"]
    )
    for row in report["predictions"][:2]:
        body = {"subject_id": row["subject_id"], "condition": row["condition"]}
        response = client.post("/predict" + suffix, json=body)
        assert response.json == {"source": "synthetic", **row}
        data = client.get("/signals/" + row["subject_id"] + suffix).json
        recording = data["recordings"][row["condition"]]
        assert np.shape(recording["traces_uv"]) == (21, 1024)
        f = np.asarray(data["frequencies"])
        for name, (start, end) in report["bands_hz"].items():
            total = (
                np.asarray(recording["mean_psd"])[(f >= start) & (f < end)].sum() * 0.5
            )
            assert total == pytest.approx(row["power"][name])
            per_channel = recording["band_power"][name]
            assert len(per_channel) == len(report["channels"])
            assert np.mean(per_channel) == pytest.approx(total)


def test_dashboard_files_and_health(client):
    assert client.get("/health").json == {"source": "synthetic", "status": "ok"}
    with client.get("/simulator/") as response:
        assert b"Signal explorer" in response.data
    for file in ["dashboard.js", "plots.js", "style.css", "mark.svg"]:
        with client.get("/static/" + file) as response:
            assert response.status_code == 200


def test_api_rejects_non_demo_inputs(client):
    for suffix in ("?effect=weak", "?effect=none&effect=strong", "?model=abc"):
        assert client.get("/model-info" + suffix).status_code == 400
    training = client.get("/model-info").json["train_subjects"][0]
    assert client.get("/signals/" + training).status_code == 404
    assert (
        client.post(
            "/predict", json={"subject_id": training, "condition": "baseline"}
        ).status_code
        == 404
    )
    for body in [
        [],
        {},
        {"subject_id": 4, "condition": "arithmetic"},
        {"subject_id": "04", "condition": "other"},
        {"subject_id": "04", "condition": "baseline", "model": "any"},
    ]:
        assert client.post("/predict", json=body).status_code == 400
    assert client.post("/predict", data="{}").status_code == 415
    assert (
        client.post(
            "/predict", data="x" * 2048, content_type="application/json"
        ).status_code
        == 413
    )
    assert client.post("/predict", data={"eeg_file": "demo.edf"}).status_code == 415


@pytest.mark.parametrize(
    "args",
    [
        ["--subjects", "1"],
        ["--seed", "-1"],
        ["--effect", "other"],
        ["--edf-dir", "abc"],
        ["--edf-layout", "eegmat"],
        ["--edf-dir", "abc", "--edf-layout", "eegmat", "--effect", "none"],
    ],
)
def test_cli_rejects_invalid_options(args, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([*args, "--output", str(tmp_path)])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_synthetic_edf_round_trip(tmp_path):
    folder = tmp_path / "pairs"
    generator = SyntheticEEGGenerator()
    generator.generate_dataset(folder, n_subjects=4, conditions=["focused", "relaxed"])
    loader = EEGDataLoader(folder)
    assert loader.get_subject_list() == ["01", "02", "03", "04"]
    assert loader.file_paths["01"]["baseline"].name == "Subject01_1.edf"
    assert loader.file_paths["01"]["arithmetic"].name == "Subject01_2.edf"
    legacy = EEGDataLoader(folder, layout="legacy-synthetic")
    assert legacy.file_paths["01"]["arithmetic"].name == "Subject01_1.edf"
    expected = SyntheticEEGGenerator().generate_pair()
    for label in expected:
        raw = loader.load_raw_data("01", label)
        np.testing.assert_allclose(raw.get_data(), expected[label], atol=5e-9)
        clean = EEGPreprocessor().preprocess(raw)
        assert clean.get_data().shape == raw.get_data().shape
        assert not np.array_equal(raw.get_data(), clean.get_data())
        with pytest.raises(ValueError, match="EOG"):
            EEGPreprocessor().preprocess(raw, remove_artifacts=True)

    for epochs in loader.create_epochs("01").values():
        assert epochs.get_data().shape == (4, 21, 256)
        assert len(BrainwaveFeatureExtractor().extract_features(epochs)) == 4

    actual = run_experiment(edf_dir=folder, layout="eegmat")
    assert actual.report["source"] == "local-edf"
    assert actual.signals == {}
    original = run_experiment(subjects=4)
    for edf, generated in zip(
        actual.report["predictions"], original.report["predictions"], strict=True
    ):
        assert edf["subject_id"] == generated["subject_id"]
        assert edf["power"] == pytest.approx(generated["power"], rel=0.001)

    (folder / "Subject01_1.edf").unlink()
    with pytest.raises(ValueError, match="No baseline"):
        run_experiment(edf_dir=folder, layout="eegmat")


@pytest.mark.parametrize(
    "names",
    [["Subject01_3.edf"], ["Subject01_1.edf", "Subject1_2.edf"], ["Subject1_1_1.edf"]],
)
def test_reject_ambiguous_edf_layout(tmp_path, names):
    for name in names:
        (tmp_path / name).touch()
    with pytest.raises(ValueError):
        EEGDataLoader(tmp_path)


def test_event_epochs_have_exactly_two_seconds():
    info = mne.create_info(["C3", "STI 014"], 128, ch_types=["eeg", "stim"])
    samples = np.zeros((2, 512))
    samples[1, 64:66] = 1
    raw = mne.io.RawArray(samples, info, verbose=False)
    epochs = EEGPreprocessor().epoch_data(raw)
    assert epochs.get_data().shape == (1, 2, 256)
    assert len(BrainwaveFeatureExtractor().extract_features(epochs)) == 1


@pytest.mark.parametrize(
    "rate,channels,duration,expected",
    [
        (128, ["C3", "F3"], 7, "at least 8 seconds"),
        (128, ["F3", "C3"], 8, "channel order"),
        (250, ["C3", "F3"], 8, "sampling rate"),
    ],
)
def test_refuse_incompatible_recordings(tmp_path, rate, channels, duration, expected):
    generator = SyntheticEEGGenerator()
    values = generator.generate_pair()["baseline"][:2]
    generator.save_to_edf(values, 128, ["C3", "F3"], tmp_path / "Subject01_1.edf")
    second = SyntheticEEGGenerator(sfreq=rate).generate_pair(duration)["arithmetic"][:2]
    generator.save_to_edf(second, rate, channels, tmp_path / "Subject01_2.edf")
    with pytest.raises(ValueError, match=expected):
        run_experiment(edf_dir=tmp_path, layout="eegmat")
