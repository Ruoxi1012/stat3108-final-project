# Frozen noise-augmentation comparison — Cici, December 3, 2026

Written before fitting or inspecting the new experiment's validation/test scores.
Question: does adding background noise **during training** improve robustness to
new noise recordings while preserving clean performance?

## Fixed comparison

- Reuse the audit exclusions and Week 3 seeded fit/validation split: 956 fit,
  239 development-validation, and 200 official-test source clips.
- Compare clean-only MFCC + StandardScaler + class-balanced linear SVM against
  the same model trained on each original plus one 10 dB and one 0 dB mixture.
  C=0.01 and seed=3108 stay fixed. No new classifier/hyperparameter grid.
- Each augmented source has three rows of weight 1/3, keeping its total SVM
  training weight equal to one. StandardScaler fits the training arm only.
- Assign training noise deterministically by hash of source ID and SNR, without
  using labels. Generate perturbations from the original source, never from
  another source's derivative. Record achieved SNR and shared limiting gain.
- Keep the original clip unmodified as the clean example. Report the complete
  pipeline effect of additive noise plus its shared peak-limiting gain; this
  experiment does not separate gain augmentation from noise augmentation.

## Separate noise sources

Use three noise categories (wind, rain, engine). `code/noise_bank.py` freezes the
ESC-50 repository revision and filenames. Training uses fold 1; validation uses
fold 2; test uses fold 5. Each role has one recording per category. Original
Freesound source IDs, filenames, and file hashes must be disjoint across roles.
The wind clip used in the earlier stress study is not in the training bank.
Preserve the ESC-50 noncommercial license and original-source metadata locally;
do not commit audio or rely on a speech denoiser that could remove bark cues.

## Development decision, frozen before official inference

Evaluate each arm on clean validation and six noisy validation conditions:
three held-out recordings, each at 10 and 0 dB. Compute the equal-weight mean
macro F1 across the six noisy conditions. For each target independently,
recommend augmented training only if:

1. mean noisy validation macro F1 improves strictly over clean-only training;
2. clean validation macro F1 drops by no more than 0.02 absolute.

Write this decision and the full validation scores to `selection.json` before
running any official-test inference. Do not change SNR, source files, C, weights,
or this rule after looking at the new results. The validation split cannot be
certified dog-disjoint because public dog/source IDs are unavailable.

## Final comparison

Refit both predeclared arms on all 1,195 eligible training sources using only
training-bank noise. This is permitted for classifier fitting; these refitted
models have no held-out probability calibration. Test both arms on the same
200 official clips in clean and six held-out-noise conditions. Include pooled
and per-breed results, class recalls/confusion matrices, exact-duplicate-weighted
sensitivity, and paired 5,000-replicate class-stratified clip-bootstrap intervals.
Use identical resampled clip indices for both arms. Also report the difference
in mean noisy F1 with shared indices across all six conditions, so the six
mixtures of one clip are not treated as six independent observations.

Save per-clip predictions, input hashes, source IDs, versions, noise assignments,
training weights, the validation decision, local fitted models, and plots.
Only compact evidence/code are committed; audio, feature caches, and joblib
bundles stay ignored. Do not replace the presentation model automatically.

## Interpretation

This tests one augmentation policy on one model family. Training and testing
share noise *categories*, but not noise recordings/source IDs. A benefit does
not establish robustness to every environment or breed. The official test has
been inspected in earlier studies, so this is exploratory confirmation, not a
new untouched test benchmark. Any clean/noisy trade-off or negative result stays
visible. Calibration and reliable/uncertain thresholds require a separate
held-out frozen-model study and are not inferred from these refitted models.
