"""Optional filters for offline MNE workflows, independent of the demo."""

import mne


class EEGPreprocessor:
    def __init__(self, l_freq=0.5, h_freq=45, notch_freq=60, ica_components=15):
        self.l_freq, self.h_freq = l_freq, h_freq
        self.notch_freq, self.ica_components = notch_freq, ica_components

    def preprocess(self, raw, apply_notch=True, remove_artifacts=False):
        """Return a filtered copy. ICA is opt-in and needs a measured EOG channel."""
        if remove_artifacts and "eog" not in raw:
            raise ValueError("ICA blink detection requires an EOG channel.")
        result = raw.copy().load_data()
        result.filter(
            self.l_freq, self.h_freq, picks="eeg", method="iir", verbose=False
        )
        if apply_notch and self.notch_freq < raw.info["sfreq"] / 2:
            result.notch_filter(
                self.notch_freq, picks="eeg", method="iir", verbose=False
            )
        if remove_artifacts:
            n_channels = len(mne.pick_types(result.info, eeg=True))
            ica = mne.preprocessing.ICA(
                n_components=min(n_channels, self.ica_components), random_state=42
            )
            ica.fit(result)
            ica.exclude, _ = ica.find_bads_eog(result)
            ica.apply(result)
        return result

    def epoch_data(self, raw, tmin=0, tmax=None, event_id=None):
        """Create event-locked epochs from a recording with a stimulus channel."""
        rate = raw.info["sfreq"]
        if tmax is None:
            tmax = tmin + (round(2 * rate) - 1) / rate
        return mne.Epochs(
            raw,
            mne.find_events(raw),
            event_id=event_id,
            tmin=tmin,
            tmax=tmax,
            baseline=(tmin, 0) if tmin < 0 <= tmax else None,
            preload=True,
        )
