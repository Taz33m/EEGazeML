# A second cohort with randomized trial order

## Plan before scoring

Does removing overall scale help when arithmetic and baseline trials are interleaved? The [EEGMat follow-up](../../docs/comparison.md#follow-up-checks) suggested it might. We will test that specific change in [Shin et al., Experiment B](https://doi.org/10.1109/TNSRE.2016.2628057) using the [NEMAR distribution](https://www.nemar.org/dataset/nm000268). The [task description](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Shin2017B.html) distinguishes randomized baseline trials from the pauses between trials.

Use each of the 29 participants, all three arithmetic sessions and all 20 marked 10-second trials per session. Use the 30 EEG channels at 200 Hz, starting at the BIDS event sample. Score each trial independently. Exclude motor imagery, near-infrared data, inter-trial pauses and unmarked resting periods. Expect 1,740 decisions, balanced within each person. Stop on missing sessions or inconsistent labels.

1. **Primary comparison.** Compare full covariance with unit trace. Use the same 4–40 Hz forward-backward Butterworth filter and OAS on independent two-second windows as in [EEGMat](../../docs/covariance.md). Average the five matrices geometrically to represent a trial. For the unit-trace variant only, divide each trial matrix by its trace. Use the same affine-invariant mean for all aggregations.
2. **Training.** Hold out every session of one person at a time. Form a mean per training person and class from their 30 trials of that class, then average those 28 person-specific means to form each class centroid. Predict subtraction if it is strictly closer. No adaptation or centering on the held-out person.
3. **Reference.** Fit the [original five-band logistic regression](../../docs/methods.md) with the same frequency boundaries, averaging across the available electrodes. Standardize and train on the other 28 participants.
4. **Report.** Give all three accuracies, class counts and paired changes. For unit trace minus full covariance, bootstrap the 29 per-person differences with 10,000 draws at seed 42 and report the percentile interval with predictions held fixed. No threshold, channel or hyperparameter selection.

The question is whether the method replicates under a different experimental protocol. The sensors, sample rate and prediction unit change. Each classifier is refitted in this cohort. This does not test transfer of fitted EEGMat weights or support pooling the two sets of scores.

## Results

The gain from unit trace did **not** replicate. [Inspect the participant counts](https://taz33m.github.io/EEGazeML/#replication) or [read the results](results.json). Each of the 87 sessions contributed ten marked trials per condition. No sessions or trials were dropped.

| Model | Rest correct | Subtraction correct | Overall | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Five bands | 487/870 | 427/870 | 914/1,740 | 52.5% |
| Full covariance | 502/870 | 455/870 | 957/1,740 | 55.0% |
| Unit trace | 506/870 | 432/870 | 938/1,740 | 53.9% |

The normalized model was down 19 decisions, or **−1.1 percentage points** relative to full covariance. The descriptive 95% interval was −5.9 to +3.6 points. It did better for 12 people, tied for four and did worse for 13. As a check, a separate fit using pyRiemann 0.12 for the geometric means and minimum-distance classifier and scikit-learn’s leave-one-group-out splitter matched all per-person class counts.

Interleaving the conditions removes the fixed-order problem in EEGMat. Changes to trial duration, recording hardware, sensor placement, dataset processing and the participant group prevent attributing the difference to order alone. These are within-study subject splits. We have no clinical or attention measurement here.

## Reproduce

Use Python 3.12 from the repository root. Add Zarr to the [project environment](../../requirements.txt) for this experiment only. The downloader reads approximately 570 MiB of public signal shards, channel metadata and markers. Choose an empty cache directory and a new result filename.

```sh
python -m pip install -r requirements.txt zarr==3.5.0
python -m experiments.shin.fetch data/shin
python -m experiments.shin.run data/shin --output results/shin.json
python -m pytest -q experiments/shin
```

The [downloader](fetch.py) selects the arithmetic sessions 1, 3 and 5 from the [NEMAR index](https://zarr.nemar.org/nm000268/zarr/index.json). All filenames include `task-imagery`, including the arithmetic sessions. We check session names, trial types, value codes and sample positions. Each [SHA-256 digest](checksums.json) covers one session in order of events TSV, channel metadata, array metadata and level-zero shards. The [reader](run.py) converts the 200 Hz level-zero signal to volts with each channel’s stored scale and offset. Only the marked samples enter the filters. The public reader contains summary counts only for this dataset.

The results file lists participants 1–29 in order, with correct counts for rest and subtraction in each row. The tests recompute the summary from those counts and exercise the fold isolation and preprocessing contracts using synthetic inputs. Rebuilding the measurements requires the separate data download.

The data come from [Shin et al. (2017)](https://doi.org/10.1109/TNSRE.2016.2628057), [Experiment B on NEMAR](https://doi.org/10.82901/nemar.nm000268), GPL-3.0, [BIDS source revision](https://github.com/nemarDatasets/nm000268/tree/62bbd2505c0f875193bb6c5b8ecb1b2c5136085d). The repository contains evaluation code, hashes and derived counts. The signal files remain at the source.

## Exploratory follow-up plan

The full covariance classifier assigned the same label to all 60 trials for 12 of 29 participants. Can an earlier session provide an individual reference? We chose this test after inspecting the results above. It requires extra data from each new person.

Reserve the first arithmetic session from **every** participant for unsupervised calibration. Do not use its condition labels for alignment or score its trials. Compare unmodified covariance with a covariance-domain adaptation of [He and Wu’s Euclidean alignment](https://arxiv.org/abs/1808.05464). Compute R as the arithmetic mean of the first 20 trial matrices and transform each later matrix C to R⁻¹ᐟ² C R⁻¹ᐟ² using the symmetric inverse square root. Use no test-session observations to estimate R. The experiment assumes a complete, balanced calibration session.

Use exactly the last two sessions in both arms, giving 40 decisions per person. Refit class means on the other 28 participants using the same two-stage geometric means. Report the paired change, resampling people as above, and the number of participants who received a single label for all 40 decisions. This addresses a different question from the calibration-free comparison.

### Calibration results

Both arms above used the same 1,160 trials. The aligned model requires an earlier recording from each person, including each held-out participant.

| Method | Rest correct | Subtraction correct | Overall | People assigned only one label |
| --- | ---: | ---: | ---: | ---: |
| Full covariance | 329/580 | 299/580 | 628/1,160 (54.1%) | 14/29 |
| First-session alignment | 335/580 | 330/580 | 665/1,160 (57.3%) | 3/29 |

The paired change was +3.2 percentage points with a descriptive 95% participant interval of −0.3 to +6.9 points. Accuracy improved for 17 people, tied for four and fell for eight. Fewer constant predictions do not guarantee higher accuracy. We would need a new sample to confirm the gain.

`run.py` computes both comparisons. The `calibration` section in [results.json](results.json) gives counts in the same order as the main study, with 20 trials per condition. In the [reader](https://taz33m.github.io/EEGazeML/#replication), download **Counts (CSV)** and use the columns beginning with `later_` for these two arms.
