# A second cohort with randomized trial order

## Plan before scoring

Does removing overall scale help when arithmetic and baseline trials are interleaved? The [EEGMat follow-up](../../docs/comparison.md#follow-up-checks) suggested it might. We will test that specific change in [Shin et al., Experiment B](https://doi.org/10.1109/TNSRE.2016.2628057) using the [NEMAR distribution](https://www.nemar.org/dataset/nm000268). The [task description](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Shin2017B.html) distinguishes randomized baseline trials from the pauses between trials.

Use each of the 29 participants, all three arithmetic sessions and all 20 marked 10-second trials per session. Use the 30 EEG channels at 200 Hz, starting at the BIDS event sample. Score each trial independently. Exclude motor imagery, near-infrared data, inter-trial pauses and unmarked resting periods. Expect 1,740 decisions, balanced within each person. Stop on missing sessions or inconsistent labels.

1. **Primary comparison.** Compare full covariance with unit trace. Use the same 4–40 Hz forward-backward Butterworth filter and OAS on independent two-second windows as in [EEGMat](../../docs/covariance.md). Average the five matrices geometrically to represent a trial. For the unit-trace variant only, divide each trial matrix by its trace. Use the same affine-invariant mean for all aggregations.
2. **Training.** Hold out every session of one person at a time. Form a mean per training person and class from their 30 trials of that class, then average those 28 person-specific means to form each class centroid. Predict subtraction if it is strictly closer. No adaptation or centering on the held-out person.
3. **Reference.** Fit the [original five-band logistic regression](../../docs/methods.md) with the same frequency boundaries, averaging across the available electrodes. Standardize and train on the other 28 participants.
4. **Report.** Give all three accuracies, class counts and paired changes. For unit trace minus full covariance, bootstrap the 29 per-person differences with 10,000 draws at seed 42 and report the percentile interval with predictions held fixed. No threshold, channel or hyperparameter selection.

The question is whether the method replicates under a different experimental protocol. The sensors, sample rate and prediction unit change. Each classifier is refitted in this cohort. This does not test transfer of fitted EEGMat weights or support pooling the two sets of scores.
