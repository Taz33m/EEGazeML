# EEGazeML

**[Explore the recordings](https://taz33m.github.io/EEGazeML/) · [Inspect all 72 predictions](https://taz33m.github.io/EEGazeML/#results) · [Methods](docs/methods.md) · [Simulator](https://taz33m.github.io/EEGazeML/simulator/)**

Can a classifier distinguish a minute of mental arithmetic from a minute of baseline EEG for someone it has never seen?

The model gave arithmetic the higher score for **31 of 36 people**. It classified both recordings correctly for just **11**. [Subject 00](https://taz33m.github.io/EEGazeML/#record/00/arithmetic) shows how that happens. The score rose from 26.40% to 43.56%, leaving both recordings below the 50% cutoff.

[![Subject 00 with 19 EEG traces, the two predictions, and a scatter plot of all 36 paired scores](docs/recordings.png)](https://taz33m.github.io/EEGazeML/#record/00/arithmetic)

Select a trace to enlarge it. Turn on **Overlay pair** to compare the same electrode across conditions. **Next error** opens another missed recording. In [Results](https://taz33m.github.io/EEGazeML/#results), change the cutoff to see which decisions flip. The ordering within each pair stays fixed.

## What the model learned

| Actual condition | Predicted baseline | Predicted arithmetic |
| --- | ---: | ---: |
| Baseline | 24 | 12 |
| Arithmetic | 15 | 21 |

Logistic regression got **45 of 72 recordings right (62.5%)**. Always predicting baseline gets 36 right. Each of the 36 folds holds out one person's two recordings and fits the scaler and classifier on the other 35 people. The inputs are five log band powers averaged across 19 scalp electrodes over the first 60 seconds of each file.

Baseline always came first. Recording order, time and artifacts can influence these scores. The target is the recording condition. This experiment cannot establish whether someone is focused or how well the model works in another population. The [protocol](docs/methods.md) covers preprocessing, the participant bootstrap and limitations.

## Replay the decisions

From the repository root, use Python 3.10 or newer. These commands work offline with the standard library.

```sh
python3 replay.py
python3 replay.py --subject 00
python3 replay.py --csv audit.csv
python3 -m src.build_site --reader-only
```

[The checker](replay.py) starts with the [saved measurements](study/report.json). It checks spectral and electrode aggregates, reconstructs each training split's scaling, tests the fitted coefficients and calculates every contribution, score and decision again. The CSV includes the intermediate values. Choose a new filename for each export.

Open `dist/index.html` directly or choose **Offline HTML** on the live site. The file contains the measurements and eight-second display previews. Replaying the decisions does not regenerate these signals or refit the models.

## Rebuild from the original recordings

Use Python 3.12 for the scientific dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.fetch_eegmat data/eegmat
python -m src.study --edf-dir data/eegmat --output results/report.json
python replay.py --report results/report.json
```

The download is about 193 MiB. Each EDF must match its [pinned checksum](study/SHA256SUMS.txt). The repository contains derived results and filtered previews. The original EDF files and demographic tables stay outside the published site.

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

Contains information from [EEG During Mental Arithmetic Tasks 1.0.0](https://physionet.org/content/eegmat/1.0.0/) by Zyma and colleagues, available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The power measurements, preview traces and predictions are derivatives.

[Zyma et al., Data (2019)](https://doi.org/10.3390/data4010014) · [Pollard et al., Nature Health (2026)](https://doi.org/10.1038/s44360-026-00096-z)
