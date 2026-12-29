# Changing the representation, keeping the test fixed

## Comparison plan

The original EEGazeML study uses a mean over electrodes in each frequency band. Does it help to preserve where each measurement came from? This comparison was specified after seeing the original results, before scoring the alternatives. It reuses the cohort. Treat this as exploratory model development, with no independent confirmation cohort.

The prediction unit is **one 60-second recording from a new person**. Use all 72 recordings from 36 people in [EEGMat 1.0.0](https://physionet.org/content/eegmat/1.0.0/), in the [original study](methods.md) order. Use only the 19 scalp electrodes. Every method receives the same first minute. For each person, fit on the other 35 people, exclude both test recordings and make each decision independently. Never use the paired constraint to force opposite labels. All decisions use zero as the boundary on the signed model output. A positive value predicts arithmetic.

1. **Five bands.** Original train-standardized log powers and logistic regression. Reuse the published decisions and verify them independently.
2. **Electrode power.** Primary comparison. Preserve the same five bands separately at all 19 electrodes. Take log₁₀ of the 95 powers, standardize each feature on the training recordings, then fit the same L2 logistic regression with C = 1. Compare this to the five-band result to isolate the effect of preserving location.
3. **Spectral shape.** Repeat the electrode model after subtracting each electrode's mean log power across bands within that recording. This removes a multiplicative gain common to that electrode's five bands. This is a robustness check on scale.
4. **Covariance.** Filter each 2-second window at 4–40 Hz. Form shrinkage covariance matrices and use the affine-invariant mean over 30 windows as one observation. Compare the unseen observation to the two training class means by Riemannian distance.
5. **CBraMod.** Freeze the released pretrained encoder, use twelve nonoverlapping 5-second inputs, pool its last hidden representations over time and fit a single ridge classifier (penalty 1) on the training people. Do not select layers or tune the head on the test predictions.
6. **Three votes.** A simple majority of electrode power, covariance and CBraMod. The five-band baseline and spectral shape check get no votes. Voting uses only three hard decisions on the same recording. There is no fitted stacking rule.

Report every method, even if worse. Compare accuracy (also balanced accuracy here), macro F1, confusion counts, people with both decisions correct, errors corrected and correct calls lost. Pair differences by subject and resample 36 subjects with replacement 10,000 times at seed 42, holding all fitted predictions fixed. Percentile intervals are descriptive and unadjusted. Overlapping training sets and reusing this dataset rule out interpreting the largest estimate as a validated winner.

As a negative control for the primary electrode model, randomly swap both labels together within each participant, independently across people, refit all 36 folds and score against the swapped labels. Repeat 999 times at seed 42. This tests whether the pipeline can recover random within-person assignments. The control cannot separate the arithmetic task from order or other systematic recording differences.

## Why these methods?

- [High Accuracy Is Not Generalization](https://www.mdpi.com/1099-4300/28/11/1275) examines how duplicate windows and person overlap distort apparent EEGMat performance. We keep every window from a person in the same fold.
- [NeuralBench](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/mental_arithmetic.html) uses five-second windows and subject separation. [BCI Report](https://bci.report/protocols/arithmetic-rest/) compares spatial, spectral, neural and frozen-encoder methods with two-second windows and five participant folds. Our unit and splits differ. Their percentages are not reference scores to beat here.
- [Barachant et al.](https://doi.org/10.1109/TBME.2011.2172210) motivate the covariance method. [Wang et al.](https://arxiv.org/abs/2412.07236) introduce CBraMod. We evaluate a frozen representation with a small fitted head. The original fine-tuning protocol addresses a different comparison.
