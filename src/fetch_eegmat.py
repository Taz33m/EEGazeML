"""Explicit, resumable download of the 72 public EEGMat 1.0.0 recordings."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://physionet.org/files/eegmat/1.0.0/"


def check(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {path.name}. Check the file before retrying."
        )


def obtain(folder, filename, expected):
    """Preserve existing files, and publish a new file only after verification."""
    path = folder / filename
    if path.exists():
        check(path, expected)
        return
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        part = Path(scratch) / filename
        with (
            urllib.request.urlopen(ORIGIN + filename, timeout=90) as source,
            part.open("xb") as output,
        ):
            shutil.copyfileobj(source, output)
        check(part, expected)
        path.hardlink_to(part)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("data/eegmat"))
    args = parser.parse_args(argv)
    manifest = (ROOT / "study/SHA256SUMS.txt").read_text(encoding="ascii")
    checksums = {
        name: digest for digest, name in (row.split() for row in manifest.splitlines())
    }
    names = [
        f"Subject{n:02d}_{condition}.edf" for n in range(36) for condition in (1, 2)
    ]
    if set(checksums) != set(names):
        parser.error("Expected the complete EEGMat 1.0.0 file manifest.")
    try:
        args.folder.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names, 1):
            obtain(args.folder, name, checksums[name])
            print(f"{i:02d}/72  verified  {name}", flush=True)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc} Re-run to resume. Existing files will be checked again.")


if __name__ == "__main__":
    main()
