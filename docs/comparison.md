# Changing the representation, keeping the test fixed

[Second study](../experiments/shin/protocol.md) · The unit-trace gain in EEGMat did not repeat in 1,740 randomized trials. The original comparison plan below covers EEGMat only.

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

## Results

[Open the comparison](https://taz33m.github.io/EEGazeML/#models) or inspect the [machine-readable decisions](../study/comparison.json). Each row uses exactly the same 36 test pairs. The last column gives the change in percentage points from the original classifier and the descriptive 95% participant bootstrap interval.

| Method | Baseline correct | Arithmetic correct | Macro F1 | Both right | Change in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five bands | 24/36 | 21/36 | 0.624 | 11/36 | — |
| Electrode power | 25/36 | 23/36 | 0.666 | 12/36 | +4.2 [−6.9, +15.3] |
| Spectral shape | 23/36 | 26/36 | 0.680 | 14/36 | +5.6 [−6.9, +18.1] |
| Covariance | 27/36 | 27/36 | 0.750 | 18/36 | +12.5 [+2.8, +23.6] |
| Frozen CBraMod | 26/36 | 27/36 | 0.736 | 19/36 | +11.1 [−1.4, +23.6] |
| Three votes | 27/36 | 27/36 | 0.750 | 20/36 | +12.5 [+1.4, +23.6] |

The **primary comparison** kept electrode locations separate. It corrected 13 errors and introduced 10, a net gain of three decisions. Its interval spans zero. Across 999 random within-person label assignments, the refitted electrode classifier averaged 50.0%. Four assignments reached at least 48 correct decisions. This control tests performance under exchangeable labels. It cannot establish that electrode power improves on the original classifier.

The [covariance model](covariance.md) corrected 18 errors and lost nine correct decisions. The [frozen encoder](../experiments/cbramod/protocol.md) finished one decision behind it. The counts alone give little reason to prefer one over the other. Pretraining was reported on TUEG, with EEGMat used as a downstream benchmark. We could not check the exact pretraining files against these recordings. The held-out split applies to every fitted classifier here.

### Inspect one decision

For [Subject 00 during arithmetic](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/mdm), the original logistic score was 43.56%, below its 50% cutoff. The covariance distances to the two training means were 4.8019 for baseline and 4.6575 for arithmetic. The smaller distance gives the correct label. For [Subject 23 at baseline](https://taz33m.github.io/EEGazeML/#models/23/baseline/mdm), the covariance classifier lost a correct prediction by a margin of about 0.013.

The [electrode maps](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/mdm/Fp1/Fp2) convert each representative covariance matrix to a correlation matrix for display. For channels i and j, the cell value is Cᵢⱼ / √(Cᵢᵢ Cⱼⱼ). The paired view is descriptive. The distance classifier never compares two held-out recordings with each other.

## Follow-up checks

After scoring the planned models, we changed one aspect of the covariance representation at a time and refit all class means. Each transformation acts on a single recording’s 19 × 19 matrix C. All four checks reuse the same cohort and are exploratory.

| Representation | Transformation | Correct | Both right |
| --- | --- | ---: | ---: |
| Diagonal only | Zero all cross-electrode terms | 46/72 | 10/36 |
| Eigenvalues only | Put the sorted eigenvalues on the diagonal | 45/72 | 10/36 |
| Total scale only | Use the trace as a one-dimensional matrix | 43/72 | 7/36 |
| Unit trace | Divide C by the sum of its diagonal entries | 57/72 | 22/36 |

Removing cross-electrode terms cost eight correct decisions relative to full covariance. Removing the overall scale while preserving the spatial relationships gained three. This suggests a specific test for another cohort. Fix the unit-trace rule in advance, compare it with full covariance, and counterbalance which condition is recorded first.

The [half-minute diagnostic](timing.md) found 54/72 correct decisions on the first halves and 55/72 on the second halves. A separate model trained to predict time within arithmetic classified only 40/72 halves correctly, yet assigned the later half a higher score for 34 of 36 people. The within-person ordering suggests drift. Baseline always preceded arithmetic, so the task and run order remain confounded.

## Reproduce the comparison

From the repository root with [project dependencies](../requirements.txt) installed, run the following commands.

```sh
python -I -S replay.py
python -m src.compare
python -m src.timing
python -m src.compare --output results/comparison.json
```

The first command verifies the original fit and scores using the standard library. The second reconstructs the alternative classifiers from the saved measurements, checks all ten sets of margins and decisions, and verifies the summary of the saved randomization counts. The third refits the timing diagnostics. The last command also reruns all 35,964 randomized fits and requires a fresh destination.

To repeat feature extraction, follow the [spectral](methods.md#reproduce-the-measurements), [covariance](covariance.md), [timing](timing.md) and [CBraMod](../experiments/cbramod/protocol.md) instructions. The [comparison program](../src/compare.py) reads the bundled measurements. Its output flag only changes the destination. The browser displays these results without any weights or raw EDF files.

Contains information from [EEG During Mental Arithmetic Tasks 1.0.0](https://physionet.org/content/eegmat/1.0.0/) by Zyma and colleagues under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
