# EEGazeML simulator and local tools

[Open the simulator](https://taz33m.github.io/EEGazeML/simulator/) · [Return to the EEGMat study](../README.md)

Explore how a classifier distinguishes two **simulated EEG conditions**. Compare paired recordings, inspect the model’s mistakes, and turn off the simulated effect to run a negative control. Everything runs locally. No dataset or saved model is needed.

![EEGazeML showing a held-out recording, model contributions, and a comparison of the two power spectra](simulator.png)

## Run the explorer

Use Python 3.12 from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.dashboard.app
```

Open [localhost on port 4230](http://127.0.0.1:4230/simulator/). On Windows, activate the environment with `.venv\Scripts\activate`. Use `--port` to change the port.

1. Select **Subject 04 → Arithmetic**. The model assigns arithmetic a score of 27.7% and incorrectly predicts baseline. Compare the signed contributions with the baseline recording.
2. Open **Channel map** and select an electrode. Both diagrams share a scale for the selected band. The positions are schematic.
3. In **Evaluation**, select a confusion matrix cell or **Errors only**. Inspect a recording, then switch **Effect** to **None** to remove the designed condition difference. The split stays fixed.

## Reproduce the results

```sh
python -m src.run_pipeline --output results/standard
python -m src.run_pipeline --effect none --output results/none
python -m src.run_pipeline --effect strong --output results/strong
```

Measured with seed 42 and 48 simulated subjects. Each run fits a fresh model.

| Simulated effect | Correct | Accuracy | Majority baseline | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| None | 12 / 24 | 50.0% | 50.0% | 0.500 |
| Standard | 18 / 24 | 75.0% | 50.0% | 0.748 |
| Strong | 22 / 24 | 91.7% | 50.0% | 0.917 |

**These results measure recovery of a pattern built into the generator.** The labels name recording conditions. The experiment cannot establish a person’s mental state or performance on human EEG. This is one small split with two correlated observations per test subject. Null accuracy can vary with the seed.

- **Signals.** Each subject contributes two 8-second recordings at 128 Hz across 21 channels. They share gain, spectral tilt and alpha peak frequency. The effect changes the relative amplitudes of simulated alpha and beta oscillations. Noise and occasional blink-like pulses vary independently of the label.
- **Features.** Welch power density uses mean-centered, 2-second Hann windows with 50% overlap. Sum bins times bin width over [0.5, 4), [4, 8), [8, 13), [13, 30), and [30, 45) Hz. Take the base-10 log of each band’s mean channel power in µV². Trace zoom and channel selection only affect the display.
- **Evaluation.** Both conditions stay together. The scaler, logistic regression and majority rule fit on 36 subjects. The remaining 12 provide the test rows. Ties favor baseline. The arithmetic score is uncalibrated. Each bar is a standardized feature times its fitted coefficient. Adding the intercept to the bar values gives the arithmetic log odds.

Each output directory contains `predictions.csv` with all held-out predictions and powers, plus `report.json` with split IDs, metrics and model details. Matrix rows are actual classes, columns are predictions, both in baseline then arithmetic order. Precision and recall use arithmetic as positive. Existing reports in the chosen directory are replaced.

Try `--seed 7`, `--subjects 96` or `--model-type random_forest`. The CLI also supports `neural_network` and `svm`. SVM scores are omitted. Only logistic regression produces signed explanations.

### How much does one seed matter?

For each seed, the benchmark keeps the same simulated subjects and split across all three effects. Each new seed generates fresh pairs and a new split. Choose an unused CSV filename to keep prior runs intact.

```sh
python -m src.benchmark --seeds 10 --csv results/seeds.csv
```

| Simulated effect | Mean accuracy | Range across seeds | Mean macro F1 |
| --- | ---: | ---: | ---: |
| None | 53.3% | 41.7–66.7% | 0.527 |
| Standard | 77.5% | 70.8–91.7% | 0.774 |
| Strong | 97.9% | 91.7–100% | 0.979 |

Seeds 0–9 each use 36 training and 12 held-out simulated subjects. The majority baseline scores 50% throughout. One run with the effect switched off still reached 66.7% on just 24 test recordings. Each range shows the lowest and highest accuracy observed in these ten runs.

## Local API

The explorer includes the API. It only serves generated examples. Add `?effect=none` or `?effect=strong` to select another run.

```sh
curl http://127.0.0.1:4230/model-info
curl http://127.0.0.1:4230/predict -H 'Content-Type: application/json' \
  -d '{"subject_id":"04","condition":"arithmetic"}'
```

Use a subject from `test_subjects` with `baseline` or `arithmetic`. The prediction endpoint returns the corresponding held-out result. See `/signals/04` for both traces and spectra, `/health` for server status and `/report.json` or `/predictions.csv` for downloads.

## Offline EDF evaluation

Test file loading with generated EDF pairs in a fresh directory.

```sh
python generate_expanded_dataset.py --subjects 8 --duration 8 --output data/example
python -m src.run_pipeline --edf-dir data/example --edf-layout eegmat --output results/edf
```

To evaluate local files, substitute a directory of complete pairs. The [EEGMat documentation](https://physionet.org/content/eegmat/1.0.0/) specifies `Subject01_1.edf` for background and `Subject01_2.edf` for arithmetic. The original loader reversed these labels. **Use `--edf-layout legacy-synthetic` only for files from the old generator with arithmetic first.** Verify filename semantics before evaluating.

The CLI requires at least four paired subjects, consistent EEG channels in the same order and a common sample rate above 90 Hz. It uses the first eight seconds of each file and fits a new model solely on that directory. Verify channel types and recording quality separately. No automatic artifact rejection runs. Reports contain subject IDs and measurements, so keep local outputs private. Only generated EDF fixtures have been tested.

## Changes and tests

The dashboard and API no longer accept uploads or load joblib files. `train_final_fixed.py` forwards to the grouped CLI. Use exported predictions and the explorer in place of the old `--predict` and `--visualize` flags. The feature extractor expects volts and at least two seconds, returns one row per epoch and labels variability statistics by their actual definitions.

```sh
python -m pytest -q -W error
```

Optional browser checks use the running local dashboard in a separate terminal.

```sh
python -m pip install playwright
python -m playwright install chromium
python tests/check_dashboard.py
```
