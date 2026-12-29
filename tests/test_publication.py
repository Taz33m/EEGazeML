"""Check the boundary between source files, published data and the simulator."""

import gzip
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from src import fetch_eegmat
from src.api.app import app
from src.build_site import reader
from src.preview import RATE, SECONDS, excerpt

ROOT = Path(__file__).resolve().parents[1]


def test_verified_download_is_resumable_and_refuses_overwrites(monkeypatch, tmp_path):
    payload = b"test recording"
    digest = hashlib.sha256(payload).hexdigest()
    name = "Subject00_1.edf"
    requests = []

    def fixture(url, **kwargs):
        requests.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(fetch_eegmat.urllib.request, "urlopen", fixture)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        fetch_eegmat.obtain(tmp_path, name, "0" * 64)
    assert not list(tmp_path.iterdir())
    fetch_eegmat.obtain(tmp_path, name, digest)
    fetch_eegmat.obtain(tmp_path, name, digest)
    assert requests == [fetch_eegmat.ORIGIN + name] * 2
    (tmp_path / name).write_bytes(b"local")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        fetch_eegmat.obtain(tmp_path, name, digest)
    assert (tmp_path / name).read_bytes() == b"local"


def test_preview_preserves_time_and_units_and_suppresses_aliasing():
    time = np.arange(500 * 60) / 500
    signals = (
        np.array([80 + 20 * np.sin(2 * np.pi * f * time) for f in (10, 105)]) * 1e-6
    )
    original = signals.copy()
    display = np.frombuffer(excerpt(signals), dtype="<i2").reshape(2, -1) / 10
    assert display.shape == (2, RATE * SECONDS)
    expected = 20 * np.sin(2 * np.pi * 10 * np.arange(display.shape[1]) / RATE)
    np.testing.assert_allclose(display[0, 16:], expected[16:], atol=0.1)
    np.testing.assert_allclose(display[1, 16:], 0, atol=0.1)
    np.testing.assert_array_equal(signals, original)
    with pytest.raises(ValueError, match="precision"):
        excerpt(signals * 500)


def test_study_is_portable_and_separate_from_simulated_api():
    with app.test_client() as client:
        page = client.get("/")
        assert page.status_code == 200 and page.mimetype == "text/html"
        assert page.data == client.get("/index.html").data
        assert b"EEGMat 1.0.0" in page.data
        assert b'src="/static/' not in page.data and b"<!--SAMPLES-->" not in page.data
        assert b"Subject00_1.edf" not in page.data
        assert b"unsafe-inline" not in page.headers["Content-Security-Policy"].encode()
        assert client.get("/model-info").json["source"] == "synthetic"
        assert client.get("/signals/00").status_code == 404
        assert client.get("/study/report.json").status_code == 404


def test_binary_preview_matches_reader_layout():
    raw = gzip.decompress((ROOT / "study/traces.bin.gz").read_bytes())
    assert struct.unpack_from("<6H", raw) == (1, 72, 19, 125, 1000, 10)
    data = np.frombuffer(raw, offset=12, dtype="<i2").reshape(72, 19, 1000)
    assert (np.ptp(data.astype(float), axis=-1) > 0).all()
    embedded = reader().split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == json.loads(
        (ROOT / "study/report.json").read_text(encoding="utf-8")
    )


def test_film_is_separate_and_seekable():
    with app.test_client() as client:
        study = client.get("/").data
        assert b'href="./film/"' in study and b"<video" not in study
        with client.get("/film/") as page:
            assert page.status_code == 200 and b'preload="none"' in page.data
        with client.get("/film/en.vtt") as captions:
            assert captions.mimetype == "text/vtt"
            assert captions.data.startswith(b"WEBVTT")
        with client.get("/film/EEGazeML.mp4", headers={"Range": "bytes=0-31"}) as clip:
            assert clip.status_code == 206 and clip.mimetype == "video/mp4"
            assert len(clip.data) == 32 and clip.data[4:8] == b"ftyp"
