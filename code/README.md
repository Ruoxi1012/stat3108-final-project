# Reproduction guide

Implemented with AI assistance; both members should review and understand the code.

## Reproduce the study

Run from the repository root. Use Python 3.12 and install `requirements.txt`
as shown in the [quick start](../README.md#reproduction-steps). CPU is sufficient
for the core pipeline, including the small CNN and frozen encoders.
Reserve a few GB for the environment, generated WAVs, and optional weights
and caches. See the [data guide](../data/README.md) for download provenance.

After retrieval and audit, run the following commands. Keep `results/local/audit`
as the manifest directory and pick a new `run_root` for each rerun. Outputs go
under ignored `results/local/` and paired audio under ignored `data/processed/`.

```bash
manifest=results/local/audit/manifest.json
run_root=results/local/reproduction
feature_cache="$run_root/week3_features.npz"

python code/baselines.py --manifest "$manifest" --cache "$feature_cache" \
  --output "$run_root/baselines" --split-seed 3108 --cnn-seeds 3108 3109 3110
python code/stress_evaluation.py --manifest "$manifest" \
  --audit results/local/audit/audit.json \
  --noise data/external/esc50/1-137296-A-16.wav \
  --cache "$feature_cache" --pairs-dir data/processed/reproduction-pairs \
  --output "$run_root/stress" --seed 3108 --bootstrap-samples 5000
python code/confidence_experiment.py --manifest "$manifest" --cache "$feature_cache" \
  --local-output "$run_root/confidence-scores" --output "$run_root/confidence" \
  --max-error 0.20 --min-retained 20
```

Use a fresh `--pairs-dir` when repeating the stress run. Compare
`baselines/summary.csv`, `stress/summary.csv`, `stress/paired_differences.csv`,
and `confidence/summary.csv` against the [checked-in baseline](../results/week3_baselines/README.md),
[stress](../results/cici_stress_evaluation/README.md), and
[confidence](../results/week6_confidence/README.md) records. Expect 0.490/0.419
pooled MFCC–SVM macro F1 and 0/200 retained confidence predictions per target.
To verify the saved stress metrics from the prediction table without downloading
data, run `python -m unittest discover -s tests -p test_stress_results.py -v`.
The full test suite also needs permission to bind to localhost.

### Reproduce the representation comparisons and final bundle

Use the same shell variables and manifest. wav2vec 2.0 downloads about
360 MB through TorchAudio on first use. The AVES-bio weights are about
369 MB. Both encoders are frozen, and the final estimator uses the run records
generated from your own manifest, which includes local audio paths.

```bash
aves_dir=results/local/models/aves
mkdir -p "$aves_dir"
curl -fL --output "$aves_dir/aves-base-bio.torchaudio.pt" \
  https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio.pt
curl -fL --output "$aves_dir/aves-base-bio.torchaudio.model_config.json" \
  https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio.model_config.json

python code/improved_baselines.py --manifest "$manifest" --cache "$feature_cache" \
  --output "$run_root/improved"
python code/pretrained_baselines.py --manifest "$manifest" \
  --week3-cache "$feature_cache" --cache "$run_root/wav2vec2_base" \
  --output "$run_root/wav2vec"
python code/bioacoustic_baselines.py --manifest "$manifest" \
  --model "$aves_dir/aves-base-bio.torchaudio.pt" \
  --config "$aves_dir/aves-base-bio.torchaudio.model_config.json" \
  --week3-cache "$feature_cache" --cache "$run_root/aves_base_bio" \
  --output "$run_root/aves"
python code/final_selection.py --manifest "$manifest" --acoustic-cache "$feature_cache" \
  --aves-cache "$run_root/aves_base_bio" --output "$run_root/final-selection"
python code/final_model.py train --manifest "$manifest" \
  --acoustic-cache "$feature_cache" --aves-cache "$run_root/aves_base_bio" \
  --aves-run "$run_root/aves/run.json" --improved-run "$run_root/improved/run.json" \
  --output results/local/final_model.joblib
```

See the [frozen-model record](../results/final_model/README.md) for expected
AVES-bio arousal and ExtraTrees valence metrics and a one-WAV prediction
command. Build to a fresh output path if a model bundle already exists.
See the [web demo setup](../web_demo/README.md) for the YAMNet screen and
browser deployment assets.

The report's [additional noise-training experiment](https://github.com/Ruoxi1012/stat3108-final-project/tree/ea74cb0d01bb415bd8d2dce09cb4892c05e8a688/results/cici_noise_augmentation)
has its own reproduction commands at the cited revision.

## Setup and verification

Python 3.12 is verified for the full pinned model/demo environment. The earlier
NumPy/SciPy-only audit was tested on Python 3.9; do not assume the expanded
requirements install on that old environment. Create a fresh Python 3.12 venv:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Download EmotionalCanines using the Git LFS instructions in `data/README.md`.
The tool reads the four released `{husky,shiba}_{train,test}_labels.csv` files
and audio under `{breed}/{split}/{audio_id}.wav`.

```bash
python code/audio_pipeline.py audit --root data/raw/EmotionalCanines --output results/local/audit
```

Outputs: `manifest.json` (per-record labels, hashes, audio QA, exclusions) and
`audit.json` (class counts, label hashes, aggregate audio QA, exact decoded
duplicates, and issues).
A nonzero exit means the audit found issues, including deviations from expected
600 train / 100 test clips per breed. Inspect all issues before proceeding.
No audio is silently repaired. Stereo is averaged for QA and paired generation.
Dog IDs are unavailable; this tool does not certify new dog-disjoint splits.
Near-duplicate detection and source-video review remain future work.

For model fitting, use only manifest rows with `model_status: include`. The
audit automatically excludes train-side copies of official-test audio, both
members of conflicting-label training duplicates, and all but the canonical
lexicographically first ID in a same-label training duplicate group. It retains
the released test rows for the official score and records the policy in
`audit.json`.

## Paired noise experiment

Use an appropriately licensed background-noise WAV and record its attribution
in your experiment notes. Choose SNRs before inspecting test results (proposed
controls: 10 dB and 0 dB, each in a separate output directory).

```bash
python code/audio_pipeline.py pairs --manifest results/local/audit/manifest.json --noise data/external/background.wav --output data/processed/noise-10db --snr-db 10 --seed 3108
```

For a smoke example instead of the full dataset, select one or more sources:

```bash
python code/audio_pipeline.py pairs \
  --manifest results/local/audit/manifest.json \
  --noise data/external/esc50/1-137296-A-16.wav \
  --output data/processed/week2-example-10db \
  --snr-db 10 --seed 3108 \
  --audio-id husky_train_00000
```

The source audio hash is checked before processing. A stable per-source seed
selects noise; noise is resampled to source sample rate. RMS mixing achieves the
requested SNR. A common gain applies to reference and mixture to prevent mixture
clipping without changing SNR. This gain is recorded, so `original` is a matched,
possibly attenuated reference rather than a bitwise copy of the source file.

Four conditions preserve source labels and official split:

- `original`: matched reference;
- `noisy`: reference plus noise;
- `enhanced`: spectral subtraction on the noisy version;
- `original_enhanced`: enhancement safety check on the matched reference.

`pairs.json` records provenance, requested and achieved SNR, and condition for
every WAV. `config.json`
records the seed and processing settings. A fresh output directory is required.
Audio and local outputs are ignored by Git.

**This enhancer is an oracle noise-profile signal-processing baseline, not a
trained AI denoiser.** It knows the added noise profile, so it is an optimistic
control, unsuitable for claiming real-world noise suppression. Compare it later
with a documented AI enhancer and evaluate affect classification on all four
conditions. No classification improvement or real-dataset result is claimed.

The synthetic tests verify achieved SNR, determinism, output duration, split
provenance, source hash enforcement, duplicate leakage detection, silent-input
rejection, and Git LFS pointer detection. They do not measure model accuracy.

## Week 3 honest baselines

Install the expanded pinned environment, regenerate the audit, and run the
baseline experiment:

```bash
pip install -r requirements.txt
python code/audio_pipeline.py audit \
  --root data/raw/EmotionalCanines \
  --output results/local/audit
python code/baselines.py \
  --manifest results/local/audit/manifest.json \
  --output results/week3_baselines \
  --cache results/local/week3_features.npz
```

The script creates one fixed 80/20 development split stratified by breed and
the joint arousal/valence label. Because public dog and source IDs are absent,
this validation set is explicitly called clip-level rather than dog-disjoint.
It tunes classical-model regularization and CNN early stopping only on this
validation set. Classical models are then refit on all 1,195 eligible training
clips; each of three CNN seeds is retrained on all eligible clips for its
validation-selected epoch count. The untouched 200-clip official test remains
the only verified unseen-dog evaluation.

Implemented Week 3 models are majority, stratified random, MFCC-summary
logistic regression, MFCC-summary linear SVM, and a small multi-task Log-Mel
CNN. Results include macro F1, balanced accuracy, ordinal MAE, quadratic
weighted kappa, severe-error rate, per-breed breakdowns, and confusion
matrices. The feature cache stays under ignored `results/local/`; small result
tables, protocol metadata, the exact split, and the presentation figure are
written to `results/week3_baselines/`.

## Confidence-aware output

See [CONFIDENCE.md](CONFIDENCE.md) for validation-only calibration, empirical
abstention thresholds, the model score export contract, and CLI commands. These
tools support the completed Week 6 real-model experiment. Under the predeclared
20% maximum validation error and minimum 20 retained clips, no threshold
qualified, so all official predictions were honestly marked uncertain.

## Final accuracy iteration and runnable model

`final_selection.py` records the five-fold development comparison and frozen
official confirmation for the last accuracy-oriented valence iteration. The
development-selected RBF SVM did not beat the earlier ExtraTrees point estimate
on unseen dogs; this negative result is retained in `results/final_selection/`.

`final_model.py` packages the strongest already-observed target-specific heads
(AVES-bio arousal and richer-acoustic valence) behind one training and inference
interface. The fitted bundle remains in ignored `results/local/`; its checked-in
model card and exact commands are in `results/final_model/`.


## Presentation preflight and demo regression tests

```bash
python code/demo_check.py --profile source
python code/demo_check.py --profile demo
python -m unittest discover -s tests -v
```

The source profile checks the integrated source, demo assets, recorded model
configuration, and presentation/report files. The demo profile also checks the
pinned installed packages, local bundle presence, and AVES weight/config hashes.
It exits nonzero and lists each missing/mismatched item. It does not deserialize
the fitted bundle or prove inference is working; start the server and try a WAV
after it passes. See `web_demo/README.md` for that final check.

`tests/test_web_demo.py` exercises real localhost HTTP requests using generated
sine-wave WAVs and a fake predictor. It covers upload format/breed/size checks,
stereo resampling, silence rejection, busy-model responses, internal failures,
and recovery from non-finite model output. It needs permission to bind localhost
in restricted environments, but needs no dog recordings or downloaded weights.


## Cici's complete breed-transfer and paired-wind study

`stress_evaluation.py` freezes the MFCC/SVM baseline at C=0.01, trains only on
eligible released training clips, evaluates all official test clips, and writes
per-clip predictions, per-breed metrics, confusion matrices, recalls, duplicate-
weighted sensitivity, and paired class-stratified bootstrap intervals. The
record at `results/cici_stress_evaluation/README.md` contains the exact commands
and all findings, including negative enhancement outcomes. Run the new
`retrieve_data.py` command first to obtain hash-verified public inputs without
Git LFS. Choose fresh output and paired-audio directories for subsequent runs.
`tests/test_stress_results.py` recomputes every checked-in F1 and paired delta
from the prediction CSV without requiring audio downloads.
