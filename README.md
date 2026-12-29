# EEGazeML

**[Compare models](https://taz33m.github.io/EEGazeML/#models) · [Second study](https://taz33m.github.io/EEGazeML/#replication) · [Explore recordings](https://taz33m.github.io/EEGazeML/) · [Study protocol](docs/comparison.md) · [Simulator](https://taz33m.github.io/EEGazeML/simulator/)**

Can a classifier distinguish mental arithmetic from baseline EEG in a person it has never seen?

A classifier that uses how electrodes vary together got **75.0%** of the minutes right in EEGMat. With the same approach refitted in [a second study](https://taz33m.github.io/EEGazeML/#replication), it got **55.0%** of the ten-second trials right. Both studies held out one person at a time. They differed in timing, participants and sensors.

| Study | People | Order | Five bands | Full covariance | Unit trace |
| --- | ---: | --- | ---: | ---: | ---: |
| [EEGMat](docs/comparison.md) | 36 | Baseline first | 45/72 | 54/72 | 57/72 |
| [Shin B](experiments/shin/protocol.md) | 29 | Randomized | 914/1,740 | 957/1,740 | 938/1,740 |

Removing overall scale from each covariance matrix gained three correct decisions in EEGMat. **That gain did not repeat** in Shin B. [Compare the held-out scores](https://taz33m.github.io/EEGazeML/#replication) by participant and condition, or inspect a single EEGMat recording below.

One failure stood out. The covariance classifier gave all 60 trials the same label for 12 of 29 people in Shin B. In a separate [calibration experiment](experiments/shin/protocol.md#calibration-results), we used an earlier session without its labels. On the same 40 later trials per person, the number receiving only one label fell from 14 to three. Accuracy moved from 54.1% to 57.3%, with uncertainty spanning zero improvement.

[![Two interactive matrices for Subject 00. The correlation between Fp1 and Fp2 falls from 0.942 at baseline to 0.750 during arithmetic.](docs/electrodes.png)](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/mdm/Fp1/Fp2)

[Select an electrode pair](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/mdm/Fp1/Fp2) to compare the two minutes. The maps show the correlations implied by each minute’s covariance matrix. The model uses the entire matrix and predicts each minute independently.

## One minute per decision in EEGMat

Every fold holds out **both** recordings from one participant. Each classifier learns from the other 35 people. Every method gets the first 60 seconds of each recording. Each recording gets one decision, even when the model processes shorter windows internally.

| Method | Correct | Accuracy | Both minutes right | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Five band averages](docs/methods.md) | 45/72 | 62.5% | 11/36 | — | — |
| [Power at each electrode](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/electrode) | 48/72 | 66.7% | 12/36 | 13 | 10 |
| [Spectral shape](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/shape) | 49/72 | 68.1% | 14/36 | 15 | 11 |
| [Riemannian covariance](docs/covariance.md) | 54/72 | 75.0% | 18/36 | 18 | 9 |
| [Frozen CBraMod + ridge](experiments/cbramod/protocol.md) | 53/72 | 73.6% | 19/36 | 15 | 7 |
| [Three-model majority](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/vote) | 54/72 | 75.0% | 20/36 | 15 | 6 |

“Fixed” and “Lost” count changes from the five-band classifier. See a [correction for Subject 00](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/mdm) and a [new error for Subject 23](https://taz33m.github.io/EEGazeML/#models/23/baseline/mdm). The Models page links all 72 decisions to their traces and exports the results as CSV.

In a [follow-up test](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/normalized), dividing each matrix by its total variance gave **57/72 (79.2%)**. We chose this test after seeing the other scores. We then fixed the rule and tested it on [randomized trials](experiments/shin/protocol.md#results).

**Baseline always came first.** A [timing check](docs/timing.md) found that the signal changed systematically during the arithmetic minute. We cannot separate the task from all effects of order or infer a person’s level of attention. The [comparison report](docs/comparison.md) includes uncertainty, shuffled labels and all four follow-up tests.

## Inspect the original classifier

[Subject 00](https://taz33m.github.io/EEGazeML/#record/00/arithmetic) illustrates the difference between ordering and classification. The five-band score rose from 26.40% to 43.56%. Both scores stayed below the 50% cutoff, so the classifier missed the arithmetic minute.

[![Subject 00 with 19 EEG traces, the two predictions, and a scatter plot of all 36 paired scores](docs/recordings.png)](https://taz33m.github.io/EEGazeML/#record/00/arithmetic)

Select a trace to enlarge it. Turn on **Overlay pair** to compare one electrode across conditions. In [Results](https://taz33m.github.io/EEGazeML/#results), change the cutoff to see which decisions flip. The ordering within each pair stays fixed.

## Replay the five-band decisions

From the repository root, use Python 3.10 or newer. These commands work offline with the standard library.

```sh
python3 replay.py
python3 replay.py --subject 00
python3 replay.py --csv audit.csv
python3 -m src.build_site --reader-only
```

[The checker](replay.py) starts with the [saved measurements](study/report.json). It checks spectral and electrode aggregates, reconstructs each training split's scaling, tests the fitted coefficients and calculates every contribution, score and decision again. The CSV includes the intermediate values. Choose a new filename for each export.

Open `dist/index.html` directly or choose **Offline HTML** on the live site. The file contains the measurements and eight-second display previews. Replaying the decisions does not regenerate these signals or refit the models.

## Refit the comparison offline

Use Python 3.12 with the project dependencies. The [saved study](study/) contains the measurements needed for the classifier fits. The [CBraMod feature dot products](experiments/cbramod/gram.json) let you refit the ridge heads without PyTorch or a checkpoint.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.compare
python -m src.timing
```

To regenerate all 999 label swaps, use `python -m src.compare --output results/comparison.json` with a fresh filename. See the [reproduction guide](docs/comparison.md#reproduce-the-comparison) for raw signal processing and the encoder.

## Rebuild from the original recordings

With the same environment active, rebuild the original spectral study.

```sh
python -m src.fetch_eegmat data/eegmat
python -m src.study --edf-dir data/eegmat --output results/report.json
python replay.py --report results/report.json
```

The download is about 193 MiB. Each EDF must match its [pinned checksum](study/SHA256SUMS.txt). The repository contains derived results and filtered previews. The original EDF files and demographic tables stay outside the published site.

To reproduce the [second study](experiments/shin/protocol.md#reproduce), install the optional Zarr dependency, download the 87 arithmetic sessions and run the separate experiment. The [published counts](experiments/shin/results.json) are available offline.

## Run and test locally

With the dependencies installed, `python -m src.dashboard.app` serves the [study](http://127.0.0.1:4230/) and a separate [simulator](http://127.0.0.1:4230/simulator/). The simulator lets you remove the effect from generated recordings and see what happens to the classifier. See the [simulator guide](docs/simulator.md) for repeatable experiments, the local API and evaluation of your own paired EDF files.

```sh
python -m pytest -q -W error
python -m src.build_site
python -m pip install playwright==1.66.1
python -m playwright install chromium
python tests/check_reader.py
```

[CI](https://github.com/Taz33m/EEGazeML/actions/workflows/checks.yml) verifies the model and exercises the local server, standalone file and static site before publishing to Pages. The public site has no upload endpoint.

## Data and attribution

Contains information from [EEG During Mental Arithmetic Tasks 1.0.0](https://physionet.org/content/eegmat/1.0.0/) by Zyma and colleagues, available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The power measurements, matrices, feature dot products, preview traces and predictions are derivatives.

[Shin et al., Experiment B on NEMAR](https://doi.org/10.82901/nemar.nm000268) · [Zyma et al., Data (2019)](https://doi.org/10.3390/data4010014) · [Pollard et al., Nature Health (2026)](https://doi.org/10.1038/s44360-026-00096-z)
