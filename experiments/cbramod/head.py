"""Fit and replay the 36 paired ridge folds from recording dot products."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ROWS = 72
LABELS = ("baseline", "arithmetic")


def margins(gram):
    """Each pair's scores depend only on its own dot products with training rows."""
    if gram.shape != (ROWS, ROWS) or not np.isfinite(gram).all():
        raise ValueError("Expected a finite 72 × 72 Gram matrix.")
    if not np.array_equal(gram, gram.T):
        raise ValueError("Expected a symmetric Gram matrix.")
    labels = np.tile([-1.0, 1.0], ROWS // 2)
    result = np.empty(ROWS)
    for first in range(0, ROWS, 2):
        test = slice(first, first + 2)
        train = np.ones(ROWS, dtype=bool)
        train[test] = False
        kernel = gram[train][:, train]
        cross = gram[test][:, train]
        # Subtract the training feature centroid from every vector.
        mean = kernel.mean(axis=0)
        centered = kernel - mean - mean[:, None] + mean.mean()
        mapped = cross - mean - cross.mean(axis=1, keepdims=True) + mean.mean()
        # Scaling vectors by the training RMS norm with ridge alpha=1 is
        # equivalent to adding its square to the unscaled kernel diagonal.
        scale_sq = np.trace(centered) / len(centered)
        if scale_sq <= 0:
            raise ValueError("No training feature variation.")
        dual = np.linalg.solve(
            centered + scale_sq * np.eye(len(centered)), labels[train]
        )
        result[test] = mapped @ dual
    return result


def predictions(gram):
    return [
        {
            "subject_id": f"{index // 2:02d}",
            "condition": LABELS[index % 2],
            "prediction": LABELS[int(value > 0)],
            "margin": float(value),
        }
        for index, value in enumerate(margins(gram))
    ]


def replay(directory=ROOT):
    triangle = json.loads((directory / "gram.json").read_text(encoding="utf-8"))
    if len(triangle) != ROWS * (ROWS + 1) // 2:
        raise ValueError("Expected the lower triangle including the diagonal.")
    gram = np.zeros((ROWS, ROWS))
    indices = np.tril_indices(ROWS)
    gram[indices] = triangle
    gram[indices[::-1]] = triangle
    rows = predictions(gram)
    saved = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    for ref, row in zip(saved["predictions"], rows, strict=True):
        for key in ("subject_id", "condition", "prediction"):
            if ref[key] != row[key]:
                raise ValueError(f"Replay mismatch in {key}.")
        if not np.isclose(ref["margin"], row["margin"], rtol=1e-8, atol=1e-9):
            raise ValueError("Replay margin mismatch.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    rows = replay(parser.parse_args().directory)
    correct = sum(row["condition"] == row["prediction"] for row in rows)
    print(f"Verified all 36 ridge folds · {correct}/{len(rows)} decisions correct")
