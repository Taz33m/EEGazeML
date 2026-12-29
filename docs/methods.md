# Distinguishing two EEGMat recording conditions

Can a classifier tell a background recording from a mental arithmetic recording for a participant excluded from training? With one minute per recording, it labeled **45 of 72 recordings correctly (62.5%)**. Always predicting background scored 36 of 72 (50.0%). The target is the recorded condition. This study cannot determine whether someone is focused.

## Read the errors

| Actual condition | Predicted baseline | Predicted arithmetic |
| --- | ---: | ---: |
| Baseline | 24 | 12 |
| Arithmetic | 15 | 21 |

Across 36 participants the model got both recordings right for 11, one right for 23, and neither right for 2. Pooled macro F1 was 0.624. With arithmetic as the positive class, precision was 21/33 and recall was 21/36.

**Within-pair ranking answers a different question.** For 31 of 36 participants, the arithmetic recording had the higher arithmetic score. There were no ties. This comparison needs both recordings and the knowledge that exactly one belongs to each condition. For example, Subject00 scored 26.40% at baseline and 43.56% during arithmetic. The order is correct, but both fall below 50%, so the arithmetic recording is misclassified.

The 2.5th and 97.5th percentiles of a participant bootstrap were 54.17% and 72.22%. Each of 10,000 draws resampled 36 participants with replacement, preserving each pair. We averaged their fractions correct using the saved predictions (`numpy.random.default_rng(42)`, linear quantiles). The models share training observations and were held fixed during resampling. This descriptive range omits uncertainty from refitting and cannot establish performance in a new population.

## Reproduce the measurements

From the repository root with Python 3.12 and the [pinned dependencies](../requirements.txt), use a dedicated directory containing the 72 public files. The first command downloads the EDFs if needed.

```sh
python -m src.fetch_eegmat data/eegmat
python -m src.study --edf-dir data/eegmat --output results/report.json
python -m src.preview --edf-dir data/eegmat --output results/traces.bin.gz
python -m pytest tests/test_study.py -q -W error
```

[The study script](../src/study.py) verifies the whole set against [72 pinned digests](../study/SHA256SUMS.txt) from [PhysioNet’s checksum manifest](https://physionet.org/files/eegmat/1.0.0/SHA256SUMS.txt) before decoding any EDF. It ignores non-EDF files. No participant table is required. The [published report](../study/report.json) stores derived measurements and public codes only. Repeated runs on the same installation should agree. Different numerical libraries may change the last digits.

### Input and quality checks

- Each public code from Subject00 to Subject35 contributes one `_1.edf` background recording and one `_2.edf` arithmetic recording. Baseline files span 80–188 seconds and arithmetic files span 62 seconds. The analysis takes samples 0 through 29,999 at 500 Hz from each file, retaining all 36 pairs.
- [MNE](https://mne.tools/) reads volts. The loader identifies each scalp channel by name, allowing the EDF prefix `EEG`, and restores the same order in every array. The order is Fp1, Fp2, F7, F3, Fz, F4, F8, T3, C3, Cz, C4, T4, T5, P3, Pz, P4, T6, O1, O2. It excludes A2–A1 and ECG.
- All 72 minutes had finite, nonconstant signals and 19 distinct scalp traces. Two contained absolute samples above 200 µV, with a maximum of 582.73 µV. This is a descriptive check. No peaks were clipped and no observations were discarded. Large transients can influence spectral power.
- The [PhysioNet description](https://physionet.org/content/eegmat/1.0.0/) mentions a 30 Hz high-pass filter. [Zyma et al., section 2.1](https://www.mdpi.com/2306-5729/4/1/14) report 0.5 Hz high-pass and 45 Hz low-pass filters. Both describe a 50 Hz notch. This analysis uses the distributed signals without assuming the discrepancy is resolved. It applies no further artifact correction, rereferencing or bandpass filter.

### Spectral measurements

For each channel, the [shared Welch implementation](../src/feature_extraction/brainwave_features.py) converts volts to µV and computes one spectrum over the full minute. It averages 59 overlapping periodograms from 2-second Hann windows with per-window mean subtraction and 1-second steps. Frequency spacing is 0.5 Hz.

Sum power density times 0.5 Hz in disjoint bands, including each lower bound and excluding the upper bound. Delta covers 0.5–4 Hz, theta 4–8, alpha 8–13, beta 13–30 and gamma 30–45. Average each band’s power in µV² over the 19 channels, then take its base-10 logarithm. These five numbers are the only model inputs.

Each entry in `predictions` also includes inspection data.

| Field | Meaning |
| --- | --- |
| `power` | Five full-minute channel means before taking logarithms |
| `band_power` | One power per channel per band, in `channels` order |
| `mean_psd` | Mean density in µV²/Hz at the 90 values in `frequencies`, including 45 Hz for display |
| `windows` | Six consecutive 10-second band summaries computed separately. Their 54 Welch segments omit the five segments spanning block boundaries, so averaging them need not reproduce the full-minute features. |

[The display preview](../src/preview.py) subtracts each channel’s full-minute mean and uses `scipy.signal.resample_poly` with line padding to low-pass filter and downsample from 500 to 125 Hz. It saves the first 8 seconds per channel as little-endian signed 16-bit integers at 0.1 µV per unit in `traces.bin.gz`. These excerpts are for viewing only. Scoring always uses the original 500 Hz measurements.

### Training and replay

The protocol was fixed before computing scores. Each of 36 folds holds out both recordings for one participant. The other 35 participants contribute 70 rows. A new `StandardScaler` estimates means and population standard deviations on those rows. A default scikit-learn 1.8 logistic regression then fits the standardized rows with L2 regularization, C = 1, an intercept, L-BFGS, tolerance 0.0001 and a 100-iteration limit. There was no hyperparameter search. The matched majority classifier fits the same 70 labels. Every training fold ties, so it predicts baseline.

To replay a row, select its `folds[subject_id]` entry. Arrays follow `feature_names` order. For each band multiply its standardized log power by the corresponding coefficient. The signed products in `contributions` add to the intercept to give arithmetic log odds. The logistic function maps this sum to `task_score`. A positive logit predicts arithmetic. Use the unrounded score when inspecting borderline cases. These scores were not calibrated against external data, and a contribution does not establish a causal effect.

The same study always recorded baseline before arithmetic. Time, sequence, recording differences or residual artifacts could distinguish the conditions. Leaving participants out of training addresses identity overlap but cannot separate these explanations. There is no independent test cohort.

## Attribution and sources

Contains information from [EEG During Mental Arithmetic Tasks, version 1.0.0](https://physionet.org/content/eegmat/1.0.0/), made available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). EEGazeML computed the spectra, display excerpts and model results.

- Zyma I, Seleznov I, Popov A, Chernykh M, Shpenkov O. [EEG During Mental Arithmetic Tasks](https://doi.org/10.13026/C2JQ1P). PhysioNet, 2018.
- Zyma I, Tukaev S, Seleznov I, Kiyono K, Popov A, Chernykh M, Shpenkov O. [Electroencephalograms during Mental Arithmetic Task Performance](https://doi.org/10.3390/data4010014). *Data* 4(1), 14, 2019.
- Pollard T, Moody BE, Lehman L, Gow B, Fernandes C, Xie C, Johnson A, Mark RG, Heldt T. [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z). *Nature Health* 1, 792–795, 2026.
