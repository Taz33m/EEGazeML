"""Optional numerical check against the authors' encoder on synthetic inputs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.study import CHANNELS

from .encoder import load_encoder
from .run import ORDER, preprocess


def check(checkpoint):
    with TemporaryDirectory() as folder:
        bad = Path(folder) / "other.pth"
        bad.write_bytes(b"not the pinned weights")
        try:
            load_encoder(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Unexpected checkpoint accepted")

    model = load_encoder(checkpoint)
    if model.training or any(
        parameter.requires_grad for parameter in model.parameters()
    ):
        raise AssertionError("Expected a frozen model in evaluation mode")

    # A 10 Hz tone with distinct microvolt amplitude for each original channel.
    wave = np.sin(2 * np.pi * 10 * np.arange(30_000) / 500)
    values = wave * np.arange(1, 20)[:, None] * 1e-6
    batch = preprocess(values)
    if batch.shape != (12, 19, 5, 200):
        raise AssertionError("Incorrect patching")
    amplitudes = np.array([CHANNELS.index(name) + 1 for name in ORDER]) / 100
    # The center of the minute avoids filter edge transients.
    np.testing.assert_allclose(batch[6, :, 2, 5].numpy(), amplitudes, rtol=0.02)

    # Reference revision b9e96100: CBraMod().eval() with proj_out = nn.Identity().
    # The reference was run once on this deterministic fixture, independent of EEGMat.
    patches = torch.arange(2 * 19 * 5 * 200, dtype=torch.float32).reshape(2, 19, 5, 200)
    with torch.inference_mode():
        actual = model((patches % 73 - 36) / 100).flatten()[::4001]
    expected = torch.tensor(
        [
            0.026716249,
            -0.112905174,
            -0.037532676,
            -0.030251198,
            0.073348492,
            -0.048822078,
            0.033685967,
            -0.263906538,
            0.193046659,
            0.021234047,
        ]
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    torch.set_num_threads(2)
    check(parser.parse_args().checkpoint)
    print(
        "Verified the pinned frozen encoder, patch layout, channel gain and reference outputs."
    )
