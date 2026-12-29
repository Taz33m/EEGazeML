"""Local EDF reader. Filename semantics follow https://physionet.org/content/eegmat/1.0.0/."""

import re
from pathlib import Path

import mne

from src.data_processing.synthetic_generator import ALIASES, CONDITIONS

LAYOUTS = {"eegmat": CONDITIONS, "legacy-synthetic": CONDITIONS[::-1]}


class EEGDataLoader:
    """Discover local paired recordings without searching outside the chosen directory."""

    def __init__(self, data_dir, layout="eegmat"):
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout. Expected one of {tuple(LAYOUTS)}.")
        self.file_paths = {}
        seen = {}
        for path in sorted(Path(data_dir).iterdir()):
            if path.suffix.lower() != ".edf":
                continue
            match = re.fullmatch(
                r"Subject([0-9]+)_([12])\.edf", path.name, re.IGNORECASE
            )
            if not match or not path.is_file():
                raise ValueError(
                    "Expected EDF filenames like Subject01_1.edf or Subject01_2.edf."
                )
            subject_id, index = match.groups()
            # Treat 01 and 1 as the same identity. Reject ambiguous duplicates.
            if seen.setdefault(int(subject_id), subject_id) != subject_id:
                raise ValueError("Inconsistent subject ID padding in EDF filenames.")
            condition = LAYOUTS[layout][int(index) - 1]
            files = self.file_paths.setdefault(subject_id, {})
            if condition in files:
                raise ValueError(f"Duplicate {condition} EDF for subject {subject_id}.")
            files[condition] = path
        self.subjects = sorted(self.file_paths, key=int)

    def load_raw_data(self, subject_id, condition):
        condition = ALIASES.get(condition, condition)
        if condition not in self.file_paths.get(subject_id, {}):
            raise ValueError(f"No {condition} EDF for subject {subject_id}.")
        return mne.io.read_raw_edf(
            self.file_paths[subject_id][condition],
            infer_types=True,
            preload=True,
            verbose=False,
        )

    def create_epochs(self, subject_id, tmin=0, tmax=None, baseline=None):
        epochs = {}
        for condition in CONDITIONS:
            raw = self.load_raw_data(subject_id, condition)
            rate = raw.info["sfreq"]
            # MNE includes the last sample. Default to exactly two seconds.
            end = tmax if tmax is not None else tmin + (round(2 * rate) - 1) / rate
            events = mne.make_fixed_length_events(raw, duration=end - tmin + 1 / rate)
            epochs[condition] = mne.Epochs(
                raw,
                events,
                tmin=tmin,
                tmax=end,
                baseline=baseline,
                preload=True,
                verbose=False,
            )
        return epochs

    def get_subject_list(self):
        return self.subjects.copy()

    def get_available_conditions(self, subject_id):
        return list(self.file_paths.get(subject_id, {}))
