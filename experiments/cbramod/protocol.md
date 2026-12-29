# Frozen CBraMod on the EEGMat recording pairs

The frozen encoder and a linear ridge classifier correctly labeled **53 of 72 recordings (73.6%)**. They classified 26 of 36 baseline recordings and 27 of 36 arithmetic recordings correctly. The five-band classifier scored 45 of 72 on those same recordings. This comparison reuses a small cohort with a fixed task order. It cannot establish generalization to another study or measure an individual's focus.

## Replay without weights or recordings

From the repository root, the first command needs only Python and NumPy. It reconstructs the 36 training problems and checks every saved decision and signed margin. The second uses the ordinary project test environment to compare the solver to scikit-learn's direct feature-space ridge fit on generated data.

```sh
python -m experiments.cbramod.head
python -m pytest -q experiments/cbramod/test_head.py
```

[gram.json](gram.json) stores the lower triangle, including the diagonal, of the 72 × 72 matrix of **unscaled recording feature dot products** in row order. [result.json](result.json) follows the [study](../../docs/methods.md) order, Subject00 through Subject35, baseline then arithmetic. A positive margin predicts arithmetic. These values are signed decision scores with no probability interpretation. Replaying dot products verifies the fitted heads. Verifying the encoder itself requires the next step.

## Regenerate from source

Tested with Python 3.12 and CPU PyTorch 2.16.0 on Apple silicon. Use a separate environment. The following commands fetch the matching public EDFs and the [authors' pretrained checkpoint](https://huggingface.co/weighting666/CBraMod/tree/500543c7e30bda1b22bfd51a49301b238dee21fd), then create a separate copy of the results.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt torch==2.16.0
python -m src.fetch_eegmat data/eegmat
curl --fail --location --proto '=https' \
  'https://huggingface.co/weighting666/CBraMod/resolve/500543c7e30bda1b22bfd51a49301b238dee21fd/pretrained_weights.pth' \
  --output data/cbramod.pth
python -m experiments.cbramod.check_encoder data/cbramod.pth
python -m experiments.cbramod.run --edf-dir data/eegmat --checkpoint data/cbramod.pth \
  --output results/cbramod
python -m experiments.cbramod.head --directory results/cbramod
```

[The loader](encoder.py) checks the exact payload length and SHA-256 digest `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` before decoding tensors with `weights_only=True` on CPU. It verifies the state dictionary strictly. The optional encoder check covers a rejected input, units, channel order and a deterministic synthetic example with stored outputs from the upstream implementation. Floating-point results can vary slightly across platforms.

## What was fixed before scoring

- **Input.** Use the [verified first 60 seconds](../../src/study.py) of all 72 recordings, retaining only the 19 scalp channels. Match the [TUEG pretraining order and filters](https://github.com/wjq-learning/CBraMod/blob/b9e961003214326972c567eff390e75b0287e32a/preprocessing/preprocessing_tueg_for_pretraining.py). Resample to 200 Hz, filter at 0.3–75 Hz, apply the 60 Hz notch and divide microvolts by 100 using the [training gain](https://github.com/wjq-learning/CBraMod/blob/b9e961003214326972c567eff390e75b0287e32a/pretrain_trainer.py). Apply these transforms within each recording. Retain every minute, including high-amplitude samples, without the pretraining corpus selection rules.
- **Representation.** Encode 12 disjoint five-second windows per minute. Each channel has five one-second patches per window. Freeze all parameters, turn dropout off and bypass the reconstruction projection. Average the final 200-dimensional tokens over 60 time positions per channel. Concatenate channels into a single 3,800-dimensional vector. Each recording contributes exactly one training or test example in each fold.
- **Training.** Hold out one participant's two recordings. Center each feature on the 70 training rows and divide all vectors by the root mean squared length of the centered training vectors. Fit linear ridge regression with penalty 1 on baseline = −1 and arithmetic = +1. Training labels have mean zero. [The dual solver](head.py) uses only training dot products and each test row's products with the training rows. Its diagonal penalty before scaling equals the mean squared training length. There is no paired normalization, layer search or hyperparameter sweep.

## Provenance and limits

[Wang et al., ICLR 2025](https://arxiv.org/html/2412.07236v6) identify the Temple University Hospital EEG Corpus as their pretraining source. The same paper **also uses EEGMat** as a downstream supervised benchmark called MentalArithmetic in Appendix E.6. Our run uses the original pretrained encoder with a new ridge head. The release lacks an itemized training manifest, so we cannot independently exclude recording or participant overlap. The paper's downstream split, 20-channel input, five-second prediction unit and fine-tuning differ from this recording-level analysis. Its benchmark score is not directly comparable.

[The authors' code](https://github.com/wjq-learning/CBraMod/tree/b9e961003214326972c567eff390e75b0287e32a) is covered by the [upstream MIT license](LICENSE.upstream). This implementation adapts its unmasked inference path. [The checkpoint](https://huggingface.co/weighting666/CBraMod) is marked Apache-2.0. No model weights or raw recordings are included here.

Contains information from [EEG During Mental Arithmetic Tasks 1.0.0](https://physionet.org/content/eegmat/1.0.0/), made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). See [data and platform citations](../../docs/methods.md#attribution-and-sources).
