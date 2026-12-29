"""Minimum distance to a Riemannian class mean on the EEGMat minute pairs.

Recompute all 36 fits from saved minute covariances by default. To repeat the
measurement step too, supply --edf-dir and a new --output JSON path.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import linalg, signal
from sklearn.covariance import oas

from src.study import (
    CHANNELS,
    CONDITIONS,
    DURATION,
    SFREQ,
    SUBJECTS,
    read_minute,
    verified_paths,
)

REPORT = Path(__file__).resolve().parents[1] / "study" / "covariance.json"
EPOCH_SECONDS = 2
TRIANGLE = np.triu_indices(len(CHANNELS))
ATTRIBUTION = (
    "Contains information from EEG During Mental Arithmetic Tasks 1.0.0 "
    "(Zyma et al., https://physionet.org/content/eegmat/1.0.0/), made available "
    "under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/)."
)
PROTOCOL = {
    "sample_rate_hz": SFREQ,
    "duration_seconds": DURATION,
    "window_seconds": EPOCH_SECONDS,
    "window_step_seconds": EPOCH_SECONDS,
    "filter": "Independent 4–40 Hz Butterworth SOS per window, order 4, forward and backward",
    "covariance": "Centered OAS in µV²",
    "encoding": "Upper triangle by row, including diagonal",
    "aggregation": "Affine-invariant Riemannian means within minute, then within class",
    "evaluation": "Both minutes held out together, one participant per fold",
    "margin": "Distance to baseline minus distance to arithmetic",
}


def window_covariances(minute):
    """Convert channel-major volts to 30 centered OAS covariances in µV²."""
    if (
        minute.shape != (len(CHANNELS), SFREQ * DURATION)
        or not np.isfinite(minute).all()
    ):
        raise ValueError(
            "Expected 19 channels of finite 500 Hz samples for one minute."
        )
    return two_second_covariances(minute, SFREQ)


def two_second_covariances(volts, rate):
    """Use the same window recipe across study durations and sampling rates."""
    sos = signal.butter(4, [4, 40], btype="bandpass", fs=rate, output="sos")
    blocks = volts.reshape(len(volts), -1, rate * EPOCH_SECONDS).transpose(1, 0, 2)
    # Each channel/window is filtered independently along its own time axis.
    filtered = signal.sosfiltfilt(sos, blocks * 1e6, axis=-1)
    return np.stack([oas(block.T)[0] for block in filtered])


def _symmetric(a):
    return (a + a.swapaxes(-1, -2)) / 2


def _positive(matrices):
    if not np.isfinite(matrices).all() or not np.allclose(
        matrices, _symmetric(matrices)
    ):
        raise ValueError("Covariances must be finite and symmetric.")
    if np.any(np.linalg.eigvalsh(matrices) <= 0):
        raise ValueError("Covariances must be positive definite.")


def riemannian_mean(covariances):
    """Equal-weight affine-invariant Fréchet mean, using Cholesky whitening.

    At the minimum the mean matrix log in whitened coordinates vanishes.
    Use a damped geodesic update and stop on this residual, not step size.
    """
    matrices = np.asarray(covariances, dtype=float)
    if (
        matrices.ndim != 3
        or not len(matrices)
        or matrices.shape[1] != matrices.shape[2]
    ):
        raise ValueError("Expected a nonempty stack of square matrices.")
    _positive(matrices)
    center = matrices.mean(axis=0)
    identity = np.eye(len(center))
    for _ in range(120):
        root = np.linalg.cholesky(center)
        inverse = linalg.solve_triangular(root, identity, lower=True)
        whitened = _symmetric(inverse @ matrices @ inverse.T)
        values, vectors = np.linalg.eigh(whitened)
        if np.any(values <= 0):
            raise ValueError("Whitened covariance lost positive definiteness.")
        logs = (vectors * np.log(values)[:, None, :]) @ vectors.swapaxes(1, 2)
        tangent = _symmetric(logs.mean(axis=0))
        if np.linalg.norm(tangent) < 1e-9:
            return center
        values, vectors = np.linalg.eigh(tangent)
        basis = root @ vectors
        center = _symmetric((basis * np.exp(values / 2)) @ basis.T)
    raise RuntimeError("The Riemannian mean did not converge.")


def distance(matrix, center):
    """Affine-invariant distance via the symmetric generalized eigenproblem."""
    values = linalg.eigvalsh(matrix, center)
    if np.any(values <= 0):
        raise ValueError("Distance requires positive definite matrices.")
    return float(np.linalg.norm(np.log(values)))


def unpack(recordings, labels=CONDITIONS):
    """Restore a participant × class × channel × channel array."""
    if len(labels) != 2 or labels[0] == labels[1]:
        raise ValueError("MDM expects exactly two distinct labels.")
    if not isinstance(recordings, dict) or set(recordings) != set(SUBJECTS):
        raise ValueError("Expected one pair for each participant 00–35.")
    packed = []
    for subject in SUBJECTS:
        pair = recordings[subject]
        if not isinstance(pair, dict) or set(pair) != set(labels):
            raise ValueError(f"Incomplete pair for participant {subject}.")
        for condition in labels:
            values = pair[condition]
            if (
                not isinstance(values, list)
                or len(values) != len(TRIANGLE[0])
                or any(type(x) not in (int, float) for x in values)
            ):
                raise ValueError(f"Invalid upper triangle for {subject} {condition}.")
            packed.append(values)
    shape = (len(SUBJECTS), len(labels), len(CHANNELS), len(CHANNELS))
    matrices = np.empty(shape)
    i, j = TRIANGLE
    matrices[..., i, j] = matrices[..., j, i] = np.reshape(packed, (*shape[:2], -1))
    _positive(matrices)
    return matrices


def class_means(matrices, holdout):
    """The participant axis keeps both held-out records out of the two fits."""
    train = np.delete(matrices, holdout, axis=0)
    return np.stack([riemannian_mean(group) for group in train.swapaxes(0, 1)])


def _check_reference(matrices, holdout, centers, distances):
    """Optional independent comparison. This package is unnecessary for replay."""
    try:
        from pyriemann.classification import MDM
    except ImportError as exc:
        raise RuntimeError("Reference checks require pyriemann==0.12.") from exc
    mask = np.arange(len(matrices)) != holdout
    x = np.concatenate(matrices[mask])
    y = np.tile([0, 1], mask.sum())
    reference = MDM(metric="riemann", n_jobs=1).fit(x, y)
    expected = reference.transform(matrices[holdout])
    if (
        not np.allclose(centers, reference.covmeans_, rtol=1e-6, atol=1e-6)
        or not np.allclose(distances, expected, rtol=1e-6, atol=1e-6)
        or not np.array_equal(distances.argmin(axis=1), expected.argmin(axis=1))
    ):
        raise ValueError(f"Reference MDM mismatch for {SUBJECTS[holdout]}.")


def predict(recordings, *, labels=CONDITIONS, check_reference=False):
    matrices = unpack(recordings, labels)
    rows = []
    for index, subject in enumerate(SUBJECTS):
        centers = class_means(matrices, index)
        distances = np.array(
            [
                [distance(minute, center) for center in centers]
                for minute in matrices[index]
            ]
        )
        if check_reference:
            _check_reference(matrices, index, centers, distances)
        for label, (d0, d1) in zip(labels, distances, strict=True):
            margin = float(d0 - d1)
            rows.append(
                {
                    "subject_id": subject,
                    "condition": label,
                    "prediction": labels[int(margin > 0)],
                    "margin": margin,
                    f"distance_{labels[0]}": float(d0),
                    f"distance_{labels[1]}": float(d1),
                }
            )
    return rows


def build(edf_dir, *, check_reference=False):
    recordings = {sid: {} for sid in SUBJECTS}
    for subject, condition, path in verified_paths(edf_dir):
        covariances = window_covariances(read_minute(path))
        representative = riemannian_mean(covariances)
        recordings[subject][condition] = representative[TRIANGLE].tolist()
    return {
        "method": "mdm",
        "description": "Spatial covariance · Riemannian minimum distance to mean",
        "attribution": ATTRIBUTION,
        "channels": list(CHANNELS),
        "protocol": PROTOCOL,
        "predictions": predict(recordings, check_reference=check_reference),
        "minute_covariances": recordings,
    }


def replay(report, *, check_reference=False):
    if (
        not isinstance(report, dict)
        or report.get("method") != "mdm"
        or report.get("channels") != list(CHANNELS)
        or report.get("protocol") != PROTOCOL
    ):
        raise ValueError("Unexpected covariance protocol or channel order.")
    return verify_rows(
        report.get("minute_covariances"),
        report.get("predictions"),
        check_reference=check_reference,
    )


def verify_rows(recordings, saved, *, labels=CONDITIONS, check_reference=False):
    """Refit each fold and check the complete, ordered prediction table."""
    if not isinstance(saved, list) or len(saved) != len(SUBJECTS) * len(labels):
        raise ValueError("Expected 72 saved predictions.")
    rows = predict(recordings, labels=labels, check_reference=check_reference)
    for i, (actual, expected) in enumerate(zip(saved, rows, strict=True)):
        if not isinstance(actual, dict):
            raise TypeError(f"Expected prediction object at index {i}.")
        for field, value in expected.items():
            item = actual.get(field)
            if isinstance(value, float):
                if type(item) in (int, float) and math.isclose(
                    item, value, abs_tol=1e-7, rel_tol=1e-7
                ):
                    continue
            elif value == item:
                continue
            raise ValueError(f"Prediction {i} differs in {field}.")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--report", type=Path, default=REPORT, help="replay saved minute covariances"
    )
    inputs.add_argument(
        "--edf-dir", type=Path, help="rebuild from the verified 72 EDFs"
    )
    parser.add_argument("--output", type=Path, help="new JSON file for a rebuild")
    parser.add_argument(
        "--check-pyriemann",
        action="store_true",
        help="compare with optional pyRiemann 0.12",
    )
    args = parser.parse_args(argv)
    if bool(args.edf_dir) != bool(args.output) or (
        args.output and args.output.suffix != ".json"
    ):
        parser.error("Use --edf-dir together with --output NEW_FILE.json.")
    try:
        if args.edf_dir:
            if args.output.exists():
                raise FileExistsError(f"Refusing to overwrite {args.output}.")
            report = build(args.edf_dir, check_reference=args.check_pyriemann)
            payload = json.dumps(report, separators=(",", ":"), allow_nan=False)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as file:
                file.write(payload + "\n")
            rows = report["predictions"]
        else:
            report = json.loads(args.report.read_text(encoding="utf-8"))
            rows = replay(report, check_reference=args.check_pyriemann)
    except (OSError, ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
        parser.error(str(exc))
    correct = sum(r["prediction"] == r["condition"] for r in rows)
    print(f"MDM · 36 held-out pairs · {correct}/72 correct ({correct / len(rows):.1%})")
    if args.check_pyriemann:
        print(
            "pyRiemann agrees on all 72 class means and 144 distances within tolerance, and every label."
        )


if __name__ == "__main__":
    main()
