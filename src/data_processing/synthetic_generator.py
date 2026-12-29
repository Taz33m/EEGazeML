"""Seeded, paired EEG-like signals. Arrays and MNE objects use volts throughout."""

from pathlib import Path

import numpy as np

from src.feature_extraction.brainwave_features import BANDS

EFFECTS = {"none": 0.0, "standard": 0.24, "strong": 0.6}
CONDITIONS = ("baseline", "arithmetic")
ALIASES = {"relaxed": "baseline", "focused": "arithmetic"}


class SyntheticEEGGenerator:
    """A toy spectral model with variation shared within a simulated subject."""

    CHANNEL_NAMES = (
        "Fp1",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "T3",
        "C3",
        "Cz",
        "C4",
        "T4",
        "T5",
        "P3",
        "Pz",
        "P4",
        "T6",
        "O1",
        "O2",
        "A1",
        "A2",
    )
    FREQ_BANDS = BANDS

    def __init__(self, sfreq=128, random_state=42, effect="standard"):
        if not np.isfinite(sfreq) or sfreq <= 90:
            raise ValueError("Sampling rate must exceed 90 Hz.")
        if effect not in EFFECTS:
            raise ValueError(f"Expected one of {tuple(EFFECTS)}.")
        self.sfreq = sfreq
        self.rng = np.random.default_rng(random_state)
        self.effect = effect

    def generate_pair(self, duration=8):
        # Each subject shares a gain, spectral tilt and alpha peak across conditions.
        gain = self.rng.lognormal(0, 0.2, (len(self.CHANNEL_NAMES), 1))
        tilt = self.rng.normal(0, 0.22)
        peak = self.rng.uniform(9, 11)
        return {
            condition: self._record(duration, gain, tilt, peak, index, True)
            for index, condition in enumerate(CONDITIONS)
        }

    def generate_eeg(self, mental_state, duration, add_artifacts=True):
        """Generate one recording. Use generate_pair for grouped experiments."""
        condition = ALIASES.get(mental_state, mental_state)
        index = CONDITIONS.index(condition)
        signal = self._record(duration, 1, 0, 10, index, add_artifacts)
        return signal, self.sfreq, list(self.CHANNEL_NAMES)

    def _record(self, duration, gain, tilt, peak, index, artifacts):
        if not np.isfinite(duration) or duration < 2:
            raise ValueError("Supply at least two seconds of signal.")
        size = round(duration * self.sfreq)
        frequencies = np.fft.rfftfreq(size, 1 / self.sfreq)
        # Only this term depends on the label. With effect=none even the noise
        # and nuisance distributions are identical for both conditions.
        contrast = (
            tilt + self.rng.normal(0, 0.16) + (2 * index - 1) * EFFECTS[self.effect]
        )
        posterior = np.array([ch[0] in "PO" for ch in self.CHANNEL_NAMES])[:, None]
        alpha = np.exp(-0.5 * ((frequencies - peak) / 1.0) ** 2)
        beta = np.exp(-0.5 * ((frequencies - 21) / 3.5) ** 2)
        shape = (
            1 / np.sqrt(1 + frequencies)
            + (0.9 + 0.5 * posterior) * np.exp(-contrast) * alpha
            + 0.55 * np.exp(contrast) * beta
        )
        noise = self.rng.normal(size=(len(self.CHANNEL_NAMES), size))
        noise += 0.35 * self.rng.normal(size=size)
        signals = np.fft.irfft(np.fft.rfft(noise) * shape, n=size)
        signals *= gain * self.rng.lognormal(0, 0.1) * 25e-6 * np.sqrt(self.sfreq / 128)
        if artifacts and self.rng.random() < 0.35:
            # An occasional simulated blink, independent of the condition.
            time = np.arange(size) / self.sfreq
            center = self.rng.uniform(0.3, duration - 0.3)
            signals[:2] += 45e-6 * np.exp(-0.5 * ((time - center) / 0.06) ** 2)
        return signals

    @staticmethod
    def save_to_edf(eeg_data, sfreq, ch_names, filepath):
        import mne

        info = mne.create_info(list(ch_names), sfreq, ch_types="eeg")
        raw = mne.io.RawArray(eeg_data, info, verbose=False)
        path = Path(filepath)
        path.parent.mkdir(exist_ok=True, parents=True)
        raw.export(path, fmt="edf", overwrite=False, verbose=False)

    def generate_dataset(self, output_dir, n_subjects=30, conditions=None, duration=8):
        """Write complete pairs in EEGMat order, independent of alias ordering."""
        if conditions is not None and {ALIASES.get(c, c) for c in conditions} != set(
            CONDITIONS
        ):
            raise ValueError("Supply both baseline and arithmetic conditions.")
        if n_subjects < 1:
            raise ValueError("Supply at least one subject.")
        for subject in range(1, n_subjects + 1):
            for index, signals in enumerate(self.generate_pair(duration).values(), 1):
                path = Path(output_dir) / f"Subject{subject:02d}_{index}.edf"
                self.save_to_edf(signals, self.sfreq, self.CHANNEL_NAMES, path)
