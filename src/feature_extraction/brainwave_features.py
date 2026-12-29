"""Shared spectral measurements. Input arrays are channels × samples in volts."""

import numpy as np
import pandas as pd
from scipy import signal

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}


def spectrum(signals, sfreq):
    """Return Welch frequencies (Hz) and power density (µV²/Hz)."""
    signals = np.asarray(signals, dtype=float)
    if not np.isfinite(sfreq) or sfreq <= 90:
        raise ValueError("Sampling rate must exceed 90 Hz.")
    if signals.ndim != 2 or not signals.shape[0] or signals.shape[1] < round(2 * sfreq):
        raise ValueError("Expected at least two seconds per channel.")
    if not np.isfinite(signals).all():
        raise ValueError("Signals must be finite.")
    return signal.welch(
        signals * 1e6,
        fs=sfreq,
        nperseg=round(2 * sfreq),
        noverlap=round(sfreq),
        window="hann",
        detrend="constant",
        scaling="density",
    )


def band_powers(frequencies, density):
    """Integrate disjoint half-open bands by summing bins (µV² per channel)."""
    width = frequencies[1] - frequencies[0]
    return {
        name: density[:, (low <= frequencies) & (frequencies < high)].sum(axis=1)
        * width
        for name, (low, high) in BANDS.items()
    }


class BrainwaveFeatureExtractor:
    """Channel and mean features for Raw, Epochs or an array in volts."""

    FREQ_BANDS = BANDS

    def __init__(self, sfreq=250):
        self.sfreq = sfreq

    def extract_features(
        self,
        data,
        include_bands=None,
        include_connectivity=False,
        include_complexity=False,
    ):
        if isinstance(data, np.ndarray):
            signals, rate = data, self.sfreq
        else:
            signals, rate = data.get_data(picks="eeg"), data.info["sfreq"]
        bands = list(BANDS) if include_bands is None else list(include_bands)
        if not bands or set(bands).difference(BANDS):
            raise ValueError(f"Choose from {tuple(BANDS)}.")
        # Retain one row per epoch. Averaging signals first cancels oscillations.
        epochs = signals if signals.ndim == 3 else [signals]
        rows = []
        for epoch in epochs:
            powers = band_powers(*spectrum(epoch, rate))
            features = {}
            for name in bands:
                for channel, power in enumerate(powers[name], 1):
                    features[f"{name}_power_ch{channel}"] = power
                features[f"{name}_power_avg"] = powers[name].mean()
                if include_connectivity:
                    features.update(self._connectivity(epoch, rate, name))
            for a, b in (
                ("theta", "beta"),
                ("alpha", "beta"),
                ("theta", "alpha"),
                ("delta", "beta"),
            ):
                if a in bands and b in bands and powers[b].mean() > 0:
                    features[f"{a}_{b}_ratio"] = powers[a].mean() / powers[b].mean()
            if include_complexity:
                # Use their actual names. These are variability statistics.
                for ch, values in enumerate(epoch, 1):
                    features[f"std_ch{ch}"] = values.std()
                    variance = values.var()
                    features[f"diff_variance_ratio_ch{ch}"] = (
                        np.diff(values).var() / variance if variance else 0
                    )
            rows.append(features)
        return pd.DataFrame(rows)

    @staticmethod
    def _connectivity(signals, rate, name):
        if len(signals) < 2 or np.any(np.ptp(signals, axis=1) == 0):
            raise ValueError("Connectivity needs at least two nonconstant channels.")
        sos = signal.butter(4, BANDS[name], btype="bandpass", fs=rate, output="sos")
        filtered = signal.sosfiltfilt(sos, signals)
        correlations = np.corrcoef(filtered)[np.triu_indices(len(signals), k=1)]
        return {
            f"{name}_connectivity_avg": correlations.mean(),
            f"{name}_connectivity_max": correlations.max(),
        }

    def extract_wavelet_features(self, signals, wavelet="db4", level=5):
        import pywt

        features = {}
        for ch, values in enumerate(signals, 1):
            for index, coefficients in enumerate(
                pywt.wavedec(values, wavelet, level=level)
            ):
                power = coefficients**2
                features[f"wavelet_energy_ch{ch}_level{index}"] = power.mean()
                p = power[power > 0]
                if p.size:
                    p = p / p.sum()
                features[f"wavelet_entropy_ch{ch}_level{index}"] = -np.sum(
                    p * np.log2(p)
                )
        return features
