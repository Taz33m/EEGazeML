"""Cache only the EEG signals and event markers for Shin Experiment B."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INDEX = "https://zarr.nemar.org/nm000268/zarr/index.json"
BASE = "https://nemar.s3.us-east-2.amazonaws.com/nm000268/zarr/"
REVISION = "62bbd2505c0f875193bb6c5b8ecb1b2c5136085d"
EVENTS = f"https://raw.githubusercontent.com/nemarDatasets/nm000268/{REVISION}/"
CHECKS = Path(__file__).with_name("checksums.json")
SESSIONS = (1, 3, 5)
IDS = range(1, 30)


def prefix(person, session):
    # The source marks every filename task-imagery. Session and events identify B.
    label = f"sub-{person}_ses-{session}arithmetic"
    return f"sub-{person}/ses-{session}arithmetic/eeg/{label}_task-imagery_run-0"


def cached(url, path):
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as stream:
                data = stream.read()
            temp = path.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(path)
            return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def sources(index):
    if index["source_commit"] != REVISION or index["data_base"] != BASE:
        raise ValueError("NEMAR source revision changed.")
    stores = {entry["path"]: entry for entry in index["stores"]}
    for person in IDS:
        for session in SESSIONS:
            key = prefix(person, session)
            item = stores[key + "_eeg.vhdr"]
            (group,) = item["groups"]
            if (
                item["trial_types"] != {"rest": 10, "subtraction": 10}
                or item["zarr"] != key + "_eeg.zarr"
                or (
                    group["name"],
                    group["n_channels"],
                    group["rate"],
                    group["shard_samples"],
                )
                != ("eeg_200hz", 30, 200, 60000)
            ):
                raise ValueError(f"Unexpected source definition for {key}")
            yield key, (group["n_samples"] + 59999) // 60000


def retrieve(root):
    index = json.loads(cached(INDEX, root / "index.json"))

    def session(item):
        key, count = item
        folder = root / key
        url = BASE + key + "_eeg.zarr/eeg_200hz/"
        cached(EVENTS + key + "_events.tsv", folder / "events.tsv")
        cached(url + "zarr.json", folder / "channels.json")
        for part in ["zarr.json", *(f"c/0/{i}" for i in range(count))]:
            cached(url + "0/" + part, folder / "signal" / part)
        print(key, flush=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(session, sources(index)))


def verify(root):
    checks = json.loads(CHECKS.read_text())
    sessions = list(sources(json.loads((root / "index.json").read_text())))
    for key, count in sessions:
        folder = root / key
        digest = hashlib.sha256()
        for name in [
            "events.tsv",
            "channels.json",
            "signal/zarr.json",
            *(f"signal/c/0/{i}" for i in range(count)),
        ]:
            digest.update((folder / name).read_bytes())
        if digest.hexdigest() != checks[key]:
            raise ValueError(f"Session bytes differ for {key}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    retrieve(args.directory)
    verify(args.directory)
    print("Verified 87 sessions.")
