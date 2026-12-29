# Classifying a minute by spatial covariance

The minimum distance to mean (MDM) classifier labeled **54 of 72 EEGMat minutes correctly (75.0%)**. It got both recordings right for 18 participants and one right for the other 18. Compared with the [five-band model](methods.md), it corrected 18 recording errors and introduced nine.

| Actual recording | Predicted baseline | Predicted arithmetic |
| --- | ---: | ---: |
| Baseline | 27 | 9 |
| Arithmetic | 9 | 27 |

For **Subject00**, the baseline minute was closer to the baseline centroid (5.707 versus 6.102). The arithmetic minute was closer to the arithmetic centroid (4.657 versus 4.802). Both labels were correct. For **Subject23**, a baseline minute landed just 0.013 closer to arithmetic. That was the closest decision and an error. See the [two distances for every recording](../study/covariance.json).

## Refit without the EDF files

From the repository root with Python 3.12 and the [project dependencies](../requirements.txt) installed, run the following commands.

```sh
python -m src.covariance
python -m pytest -q tests/test_covariance.py
```

The first command reconstructs 72 symmetric matrices from `minute_covariances[subject_id][condition]`. Each list contains the 190 upper-triangle entries, including the diagonal, in row order using the report’s channel list. It checks positive definiteness, refits all 36 folds and verifies both distances, the margin and the prediction for every minute. The stored matrices are the starting point for this replay.

To repeat signal processing from [verified local files](methods.md#reproduce-the-measurements), choose a fresh filename.

```sh
python -m src.covariance --edf-dir data/eegmat --output results/covariance.json
python -m src.covariance --report results/covariance.json
```

## One fixed procedure

1. Take the same first 60 seconds at 500 Hz and the same 19 scalp electrodes as the original study. Split each minute into 30 consecutive two-second windows. Filter each window independently using a fourth-order Butterworth 4–40 Hz bandpass design with SciPy’s forward and backward second-order sections filter.
2. Estimate one centered [OAS covariance](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.OAS.html) per window, with samples in µV. Covariances capture how electrodes vary together. Shrinkage toward a scaled identity stabilizes low-variance directions. No trace normalization, paired scaling or test-participant adaptation is applied.
3. Aggregate the 30 matrices into one [affine-invariant Riemannian mean](https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.geometry.mean.mean_riemann.html) per minute. The mean minimizes the sum of squared distances on positive definite matrices. This two-stage procedure gives each training minute equal weight.
4. Hold out both minutes of one participant. For each class, compute the Riemannian mean of the other 35 participants’ minute matrices. [MDM](https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.classification.MDM.html) chooses the nearer class centroid for each held-out minute independently. The distance is the Euclidean norm of the log generalized eigenvalues. A positive margin (baseline distance minus arithmetic distance) predicts arithmetic. Ties go to baseline. Margins are distances on this scale, without probability calibration.

The [implementation](../src/covariance.py) uses Cholesky whitening and half-step updates. It requires the norm of the mean whitened matrix logarithm to fall below 10⁻⁹ within 120 iterations. Regression tests cover an analytic two-matrix solution, the independent mean equation, filtering across window boundaries and exclusion of both test recordings.

## Independent check and comparison limits

With optional `pyriemann==0.12` installed, `python -m src.covariance --check-pyriemann` compares all 72 class centroids and 144 distances with pyRiemann’s MDM (absolute and relative tolerance 10⁻⁶) and requires exact agreement on labels. A separate cross-check using pyRiemann for the window covariance estimates and minute means too reproduced all 72 decisions. Its largest absolute distance discrepancy was below 2 × 10⁻⁹.

[BCI Report’s EEGMat benchmark](https://bci.report/protocols/arithmetic-rest/) motivated this comparison. Its [secondary MDM result](https://bci.report/methods/riemannian/) is 71.5% balanced accuracy for 2,160 individual two-second windows across five participant-disjoint folds. Here the unit of prediction is a full minute, aggregation precedes fitting, and there are 36 leave-one-participant-out folds. The percentages cannot establish a ranking across those protocols.

The procedure was fixed before scoring this comparator. All methods reuse the same small cohort. Baseline always preceded arithmetic, so the classifier could pick up recording order, artifacts or other changes across runs. The result describes classification of the recorded conditions.

Contains information from [EEG During Mental Arithmetic Tasks 1.0.0](https://physionet.org/content/eegmat/1.0.0/) by Zyma et al., made available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).
