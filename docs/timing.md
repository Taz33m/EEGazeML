# Does the covariance classifier see recording time?

Condition accuracy was similar for the first and second halves of each minute. **The arithmetic recordings also show a strong shift in the ordering of the timing scores.** The distinction matters because a classifier can put two observations on the same side of its decision boundary while consistently assigning one a higher score.

## Four separate fits

Each row below holds out two observations for each of 36 participants. For the condition tasks, the two observations are baseline and arithmetic in the same half. For the timing controls, they are the first and second halves of the same recording. Each class contributes 36 observations. A constant prediction scores 36/72.

| Question | First listed class correct | Second listed class correct | Total correct | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Baseline vs arithmetic, 0–30 s | 27 | 27 | 54/72 | 75.0% |
| Baseline vs arithmetic, 30–60 s | 26 | 29 | 55/72 | 76.4% |
| First vs second half, baseline | 18 | 19 | 37/72 | 51.4% |
| First vs second half, arithmetic | 19 | 21 | 40/72 | 55.6% |

Switching the condition classifier from the first to the second half changed five recording decisions. Of the 72 recordings, 52 were correct in both halves and 15 were wrong in both. Three changed from wrong to correct, and two changed from correct to wrong.

## What happened within each pair?

The first three columns count participants by the number of correct predictions for their pair. The last column is a separate descriptive check. It counts pairs in which the true second class received a strictly higher signed margin than the first. No margins tied within a pair.

| Task | Both correct | One correct | Neither correct | Ordered correctly |
| --- | ---: | ---: | ---: | ---: |
| Condition, first half | 18 | 18 | 0 | 31/36 |
| Condition, second half | 19 | 17 | 0 | 30/36 |
| Timing, baseline | 1 | 35 | 0 | 23/36 |
| Timing, arithmetic | 4 | 32 | 0 | 34/36 |

For **Subject00** in the arithmetic timing task, the first half had a margin of +0.195 and the second +0.211. Both were classified as second halves because both margins were positive. Their order was correct. This comparison requires seeing the pair and knowing it contains one observation of each class. It cannot be used as the accuracy of a single observation.

The timing controls probe drift during each run. The within-pair pattern in arithmetic is consistent with systematic change during that minute, even though the classifier made only 40 correct decisions out of 72. The ranking check is exploratory. The recordings alone cannot identify the reason for the change.

**Baseline always came first.** None of these tests separates the condition from run order, recording setup, fatigue or other differences between runs. A study that varies condition order across participants would be needed to address that confounding directly.

## Reproduce the diagnostic

The [implementation](../src/timing.py) takes the first 60 seconds of the same [verified EEGMat files](methods.md#reproduce-the-measurements). It applies the [unchanged covariance procedure](covariance.md) to each independent two-second window on 19 scalp channels at 500 Hz. Each half contains 15 windows, with the first half ending just before sample 15,000 and the second beginning there. Filtering never crosses a window boundary. The Riemannian mean of the 15 unnormalized OAS matrices represents one half.

The four tasks reuse these 144 half-minute matrices. For each task and held-out participant, the model fits a fresh centroid per class from the other 35 participants. The signed margin is distance to the first listed centroid minus distance to the second. A positive margin predicts the second class. No tuning or participant-specific centering is used. These diagnostics reuse participants and should be read together.

With the [project dependencies](../requirements.txt) installed, run from the repository root.

```sh
python -m src.timing
python -m pytest -q tests/test_timing.py
```

The [saved evidence](../study/timing.json) contains the upper triangles in `half_covariances[subject_id][condition][half]`. Each task lists its labels and 72 decisions, including both distances. The `condition` field gives the true task class, either the recording condition or the timing label. Replay refits all 144 folds and checks all 288 decisions without the EDFs. With optional `pyriemann==0.12` installed, add `--check-pyriemann` to compare centroids, distances and labels independently.

To regenerate the matrices and decisions from local EDFs, use a fresh output filename.

```sh
python -m src.timing --edf-dir data/eegmat --output results/timing.json
python -m src.timing --report results/timing.json
```

Contains information from [EEG During Mental Arithmetic Tasks 1.0.0](https://physionet.org/content/eegmat/1.0.0/) by Zyma et al., made available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).
