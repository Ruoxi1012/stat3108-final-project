# What changed, and which model to use

Cici's completed experiment trained on original dog clips plus background-noise
mixtures. This is a training intervention, unlike the earlier study that only
corrupted test audio. Both arms use MFCC features and the same SVM settings.
It is not an AVES fine-tuning experiment.

## Observed official-test results

| Target | Clean training: clean F1 | Augmented training: clean F1 | Clean training: mean noisy F1 | Augmented training: mean noisy F1 |
|---|---:|---:|---:|---:|
| Arousal | 0.490 | 0.506 | 0.356 | 0.445 |
| Valence | 0.419 | 0.407 | 0.406 | 0.396 |

The arousal noisy-condition mean improves by **0.089 macro F1**, with a paired
class-stratified clip-bootstrap 95% interval **+0.054 to +0.123**. All six
individual noisy arousal comparisons improve in this run. These are
condition-specific, unadjusted intervals, not a guarantee over every noise,
dog, or multiple-comparison family. The test contains only one held-out wind,
one rain, and one engine recording, each mixed at two SNRs.

The valence mean changes by **-0.010**, with interval **-0.042 to +0.022**.
Rain at 0 dB worsens particularly. Preserve this negative result.

## Decision made before official testing

On development validation, augmentation improves average noisy arousal F1 by
0.080 and changes clean arousal F1 by -0.001, meeting the predeclared rule.
Valence changes by -0.006 on noisy conditions and -0.027 on clean validation,
so it fails the same rule. `selection.json` was saved before official inference.
The recommendation is therefore **noise-augmented arousal and clean-only
valence for this MFCC/SVM study**. It was not chosen from official-test results.

## Reuse the locally trained classifiers

The run saved four trusted fitted classifiers (both arms, both targets) under
ignored `results/local/cici-noise-augmentation/models.joblib`. After training:

```bash
python code/predict_noise_robust.py \
  --audio data/raw/EmotionalCanines/husky/test/husky_test_00000.wav
```

The helper uses the validation-selected arm per target, checks the bundle and
selection hashes against run.json, and outputs `research_output_only` labels
plus explicitly uncalibrated score distributions. Input must be a readable
16 kHz WAV; stereo is averaged consistently with training. Only load locally
created, trusted joblib files: this format can execute code during loading.
These scores do not inherit the separate calibrated-confidence experiment.

The models are not committed. Another checkout must reproduce training first.
The checked-in prediction CSV and evidence tests can be inspected without audio
or model downloads.

## Relation to the current presentation model

The final presentation/demo currently uses AVES arousal and ExtraTrees valence.
This study's clean arousal F1 (0.506) does not exceed the AVES clean point estimate
(0.535); the six noisy conditions were not evaluated here with AVES. It would be
incorrect to claim this is a better overall final model or silently replace the
browser model. A later AVES/ExtraTrees augmentation comparison requires its own
fixed development protocol and new evaluation evidence.

A defensible presentation statement is: “Training on varied background noise
improved the simpler baseline's arousal robustness on new noise recordings,
while valence did not benefit. We preserved the negative result and selected the
training policy using validation evidence, not the official-test scores.”

AI assistance: Codex helped Cici implement, run, test, and document the study.
The team should understand noise-source separation, per-source weights, the
validation decision, and clip-bootstrap limitations before presenting it.
