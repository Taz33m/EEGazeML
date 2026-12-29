"""Exercise preprocessing and held-out isolation with generated data."""

import unittest

import numpy as np
import pandas as pd

from src.feature_extraction.brainwave_features import BrainwaveFeatureExtractor
from src.models.classifier import MentalStateClassifier


class IsolationTests(unittest.TestCase):
    def test_two_sine_waves_with_opposite_phase(self):
        # A sine wave with amplitude A has power A**2 / 2.
        # Opposed epochs would cancel if averaged in the time domain.
        for rate in (128, 250, 500):
            with self.subTest(hz=rate):
                t = np.arange(rate * 4) / rate
                channels = np.array(
                    [
                        3e-6 * np.sin(2 * np.pi * 10 * t),
                        7e-6 * np.sin(2 * np.pi * 20 * t),
                    ]
                )
                epochs = np.stack([channels, -channels])
                rows = BrainwaveFeatureExtractor(rate).extract_features(epochs)
                self.assertEqual(len(rows), 2)
                for band, index, power in [
                    ("alpha", 1, 4.5),
                    ("beta", 2, 24.5),
                    ("alpha", 2, 0),
                    ("beta", 1, 0),
                ]:
                    np.testing.assert_allclose(
                        rows[f"{band}_power_ch{index}"], power, atol=1e-9
                    )

    def test_held_out_outliers_cannot_change_fit(self):
        rng = np.random.default_rng(520)
        features = pd.DataFrame(rng.normal(size=(48, 4)), columns=list("abcd"))
        groups = np.repeat(np.arange(24), 2)
        labels = np.tile([0, 1], 24)

        def run(data):
            model = MentalStateClassifier(random_state=9)
            model.train_and_evaluate(data, labels, groups=groups)
            train, test = model.train_indices_, model.test_indices_
            self.assertFalse(set(groups[train]) & set(groups[test]))
            self.assertEqual(sorted([*train, *test]), list(range(len(features))))
            self.assertEqual(model.baseline_metrics_["accuracy"], 0.5)
            return model

        original = run(features)
        changed = features.copy()
        changed.iloc[original.test_indices_] += 1000000
        repeat = run(changed)
        np.testing.assert_array_equal(original.test_indices_, repeat.test_indices_)
        for step, field in [
            ("scaler", "mean_"),
            ("scaler", "scale_"),
            ("classifier", "coef_"),
            ("classifier", "intercept_"),
        ]:
            np.testing.assert_allclose(
                getattr(original.pipeline[step], field),
                getattr(repeat.pipeline[step], field),
                rtol=1e-11,
                atol=1e-12,
            )


if __name__ == "__main__":
    unittest.main()
