<a href="https://taz33m.github.io/EEGazeML/film/">
  <img src="docs/film.svg" width="100%" alt="EEGazeML — Which one’s doing math? Watch the one-minute film about two EEG recordings from Subject 00.">
</a>

**[Watch the film](https://taz33m.github.io/EEGazeML/film/)** &nbsp; / &nbsp; [Explore recordings](https://taz33m.github.io/EEGazeML/) &nbsp; / &nbsp; [Compare models](https://taz33m.github.io/EEGazeML/#models) &nbsp; / &nbsp; [Second study](https://taz33m.github.io/EEGazeML/#replication) &nbsp; / &nbsp; [Methods](docs/comparison.md)

## Can EEG tell us when someone is doing mental arithmetic?

Both traces above come from the same electrode on the same person. In one recording they’re resting. In the other they’re repeatedly subtracting a number in their head. **The first classifier called both of them rest.**

[Open Subject 00](https://taz33m.github.io/EEGazeML/#record/00/arithmetic) and switch between the two minutes. The model’s arithmetic score rises from 26.40% to 43.56%, short of the 50% cutoff. It averaged the power in five frequency bands across the scalp. What did it miss?

[![Subject 00. The correlation between Fp1 and Fp2 falls from 0.942 at baseline to 0.750 during arithmetic. Open the interactive electrode maps.](docs/electrodes.png)](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/mdm/Fp1/Fp2)

[Inspect Fp1 and Fp2 →](https://taz33m.github.io/EEGazeML/#models/00/arithmetic/mdm/Fp1/Fp2) &nbsp; These two electrodes move more closely together at rest. A second model kept track of how **all 19 electrodes** varied together. It got both minutes right. Each decision used a full minute, even though the film shows only a few seconds.

## What happens with a new person?

We held out one person at a time and trained on everyone else. In EEGMat, the covariance model got nine more recordings right than the five-band model. But rest always came first. [Timing alone left a measurable signature](docs/timing.md), so we tried the same approach in a second study with randomized trial order.

| Study | People | Decision | Five bands | Covariance |
| :--- | ---: | :--- | ---: | ---: |
| [EEGMat](https://taz33m.github.io/EEGazeML/#models) | 36 | 60 seconds | 45/72 · 62.5% | **54/72 · 75.0%** |
| [Shin B](https://taz33m.github.io/EEGazeML/#replication) | 29 | 10 seconds | 914/1,740 · 52.5% | **957/1,740 · 55.0%** |

The advantage shrank. We refitted each model within each study. The participants, sensors and trial lengths changed along with the order, so the difference can’t tell us how much timing mattered.

**One answer, 60 times.** For 12 of the 29 people in Shin B, the covariance model gave every trial the same label. [Inspect the participant counts](https://taz33m.github.io/EEGazeML/#replication) or [read the calibration experiment](experiments/shin/protocol.md#calibration-results).

<details>
<summary><strong>What changed after calibration?</strong></summary>

We used each person’s first session without its labels, then compared both approaches on the same 40 later trials per person. The number of people receiving only one label fell from 14 to three. Accuracy rose from 54.1% to 57.3%. The uncertainty interval included zero improvement.

</details>

<details>
<summary><strong>All six EEGMat models, corrections and new errors</strong></summary>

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

Removing overall scale gained three correct decisions in EEGMat. That gain did not repeat on Shin B, where unit-trace covariance got 938 of 1,740 trials right, compared with 957 for full covariance.

</details>

<details>
<summary><strong>Trace viewer and decision threshold</strong></summary>

[![Subject 00 with 19 EEG traces, the two predictions, and a scatter plot of all 36 paired scores](docs/recordings.png)](https://taz33m.github.io/EEGazeML/#record/00/arithmetic)

Select a trace to enlarge it. Turn on **Overlay pair** to compare one electrode across conditions. In [Results](https://taz33m.github.io/EEGazeML/#results), change the cutoff to see which decisions flip. The ordering within each pair stays fixed.

</details>

## Replay the results

From the repository root, use Python 3.10 or newer. These commands work offline with the standard library.

```sh
python3 replay.py
python3 replay.py --subject 00
python3 replay.py --csv audit.csv
python3 -m src.build_site --reader-only
```

[The checker](replay.py) starts with the [saved measurements](study/report.json). It checks spectral and electrode aggregates, reconstructs each training split's scaling, tests the fitted coefficients and calculates every contribution, score and decision again. The CSV includes the intermediate values. Choose a new filename for each export.

Open `dist/index.html` directly or choose **Offline HTML** on the live site. The file contains the measurements and eight-second display previews. Replaying the decisions does not regenerate these signals or refit the models.

The [film](https://taz33m.github.io/EEGazeML/film/) includes chapter links, captions and a transcript. The MP4 is a separate [download](https://taz33m.github.io/EEGazeML/film/EEGazeML.mp4). It stays outside the portable study file.

<details>
<summary><strong>Refit the comparison offline</strong></summary>

Use Python 3.12 with the project dependencies. The [saved study](study/) contains the measurements needed for the classifier fits. The [CBraMod feature dot products](experiments/cbramod/gram.json) let you refit the ridge heads without PyTorch or a checkpoint.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.compare
python -m src.timing
```

To regenerate all 999 label swaps, use `python -m src.compare --output results/comparison.json` with a fresh filename. See the [reproduction guide](docs/comparison.md#reproduce-the-comparison) for raw signal processing and the encoder.

</details>

<details>
<summary><strong>Rebuild from the original recordings</strong></summary>

With the same environment active, rebuild the original spectral study.

```sh
python -m src.fetch_eegmat data/eegmat
python -m src.study --edf-dir data/eegmat --output results/report.json
python replay.py --report results/report.json
```

The download is about 193 MiB. Each EDF must match its [pinned checksum](study/SHA256SUMS.txt). The repository contains derived results and filtered previews. The original EDF files and demographic tables stay outside the published site.

To reproduce the [second study](experiments/shin/protocol.md#reproduce), install the optional Zarr dependency, download the 87 arithmetic sessions and run the separate experiment. The [published counts](experiments/shin/results.json) are available offline.

</details>

<details>
<summary><strong>Run and test locally</strong></summary>

With the dependencies installed, `python -m src.dashboard.app` serves the [study](http://127.0.0.1:4230/) and a separate [simulator](http://127.0.0.1:4230/simulator/). The simulator lets you remove the effect from generated recordings and see what happens to the classifier. See the [simulator guide](docs/simulator.md) for repeatable experiments, the local API and evaluation of your own paired EDF files.

```sh
python -m pytest -q -W error
python -m src.build_site
python -m pip install playwright==1.66.1
python -m playwright install chromium
python tests/check_reader.py
```

[CI](https://github.com/Taz33m/EEGazeML/actions/workflows/checks.yml) verifies the model and exercises the local server, standalone file and static site before publishing to Pages. The public site has no upload endpoint.

</details>

## Data and attribution

Contains information from [EEG During Mental Arithmetic Tasks 1.0.0](https://physionet.org/content/eegmat/1.0.0/) by Zyma and colleagues, available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The power measurements, matrices, feature dot products, preview traces and predictions are derivatives.

[Shin et al., Experiment B on NEMAR](https://doi.org/10.82901/nemar.nm000268) · [Zyma et al., Data (2019)](https://doi.org/10.3390/data4010014) · [Pollard et al., Nature Health (2026)](https://doi.org/10.1038/s44360-026-00096-z)
