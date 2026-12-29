"""Generate the fixed CBraMod comparison from local, verified inputs."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import torch

from src.study import CHANNELS, SFREQ, read_minute, verified_paths

from .encoder import REVISION, SHA256, load_encoder
from .head import ROOT, ROWS, predictions

ORDER = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "Fz",
    "Cz",
    "Pz",
)
RATE = 200


def preprocess(values):
    """Use the TUEG channel order, filter sequence and amplitude units."""
    reordered = values[[CHANNELS.index(ch) for ch in ORDER]]
    info = mne.create_info(list(ORDER), SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(reordered, info, verbose=False)
    raw.resample(RATE, verbose=False)
    raw.filter(l_freq=0.3, h_freq=75, verbose=False)
    raw.notch_filter(60, verbose=False)
    patches = raw.get_data(units="uV").reshape(19, 12, 5, RATE)
    return torch.from_numpy(patches.transpose(1, 0, 2, 3)).float() / 100


@torch.inference_mode()
def encode(model, values):
    patches = preprocess(values)
    # The batch dimension holds disjoint windows from ONE minute, never a pair.
    tokens = model(patches)
    if tokens.shape != (12, 19, 5, 200) or not torch.isfinite(tokens).all():
        raise ValueError("Invalid frozen encoder output.")
    return tokens.double().mean(dim=(0, 2)).flatten().numpy()


def write_results(directory, vectors):
    if vectors.shape != (ROWS, 19 * 200):
        raise ValueError("Expected one 3,800-dimensional vector per EEGMat recording.")
    gram = vectors @ vectors.T
    # Use exactly the stored lower triangle, even on BLAS implementations that
    # compute the two halves separately with slightly different roundoff.
    gram = np.tril(gram) + np.tril(gram, -1).T
    result = {
        "method": "cbramod",
        "description": "Frozen CBraMod with per-channel temporal averaging and a linear ridge head",
        "attribution": (
            "Contains information from EEG During Mental Arithmetic Tasks 1.0.0 "
            "(Zyma et al., https://physionet.org/content/eegmat/1.0.0/), made available "
            "under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/). "
            "CBraMod by Wang et al., https://huggingface.co/weighting666/CBraMod (Apache-2.0)."
        ),
        "checkpoint_revision": REVISION,
        "checkpoint_sha256": SHA256,
        "predictions": predictions(gram),
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in [
        ("gram", gram[np.tril_indices(ROWS)].tolist()),
        ("result", result),
    ]:
        (directory / f"{name}.json").write_text(
            json.dumps(content, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
            newline="\n",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = load_encoder(args.checkpoint)
    vectors = []
    for index, (_, _, path) in enumerate(verified_paths(args.edf_dir), start=1):
        vectors.append(encode(model, read_minute(path)))
        if index % 12 == 0:
            print(f"Encoded {index}/{ROWS}", flush=True)
    write_results(args.output, np.stack(vectors))


if __name__ == "__main__":
    main()
