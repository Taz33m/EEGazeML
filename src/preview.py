"""Build display data from the verified EEGMat files, separately from scoring."""

import argparse
import gzip
import struct
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from src.study import CHANNELS, SFREQ, read_minute, verified_paths

# Little-endian int16, in report prediction / channel / time order.
# Header stores format revision, row count, channel count, sample rate,
# number of samples per channel and number of integer units per microvolt.
HEADER = struct.Struct("<6H")
RATE, SECONDS, UNITS = 125, 8, 10


def excerpt(values):
    centered = values - values.mean(axis=1, keepdims=True)
    preview = resample_poly(centered, RATE, SFREQ, axis=1, padtype="line")
    ticks = np.rint(preview[:, : RATE * SECONDS] * 1e6 * UNITS)
    if not np.isfinite(ticks).all() or np.max(np.abs(ticks)) > 32767:
        raise ValueError("A trace cannot be represented at 0.1 µV precision.")
    return ticks.astype("<i2").tobytes()


def build(edf_dir):
    paths = list(verified_paths(edf_dir))
    data = bytearray(
        HEADER.pack(1, len(paths), len(CHANNELS), RATE, RATE * SECONDS, UNITS)
    )
    for _, _, path in paths:
        data.extend(excerpt(read_minute(path)))
    return gzip.compress(bytes(data), compresslevel=9, mtime=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build(args.edf_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(f"Wrote {len(payload):,} bytes of filtered display samples to {args.output}")


if __name__ == "__main__":
    main()
