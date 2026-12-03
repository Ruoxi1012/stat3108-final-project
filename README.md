# Bark Beyond Identity

**Auditing and Improving Cross-Dog Generalization in Canine Vocal Affect Recognition**

STAT UN3108 Applied Deep Learning and AI Final Project, Fall 2026

Team members: Ruoxi Zhao and Cici Zeng

## Live demo

**[Open the Bark Beyond Identity demo](https://opposite-shadows-pgp-brighton.trycloudflare.com/)**.
Choose Siberian Husky or Shiba Inu, then select **Start recording**.
Select **Stop & analyze** to submit the clip and see both research predictions.
For a prerecorded clip, use **Upload a WAV instead**.

This temporary link requires both the demo server and its tunnel to be running. See the
[presentation](poster/bark_beyond_identity_final_presentation.pdf) and
[two-page report](report/bark_beyond_identity_2page_report.pdf).
The [web demo source and setup guide](web_demo/README.md)
explain how to run it locally.

## Project overview

Can a model infer affect-related information from a short dog vocalization, or is it mainly memorizing the dog, breed, recording source, or background? We will study audio-only prediction of **arousal** (low, medium, high) and **valence** (negative, neutral, positive) using the open EmotionalCanines dataset.

We deliberately use the phrase **vocal affect recognition**, not “dog emotion translation.” The labels are human annotations derived from video context and observable behavior; they are not direct measurements of a dog's private emotional state and are not suitable for veterinary diagnosis.

## Research questions

1. How much does realistic background noise reduce classification performance, and can audio enhancement recover that performance without removing useful vocal cues?
2. Can a model trained on some dogs accurately classify vocalizations from dogs it has never encountered, including transfer between the two available breeds?
3. Can the system provide useful probabilities and decline to make a prediction when its confidence is too low?

## Confirmed innovation plan

The project is a **robustness, generalization, and reliability study**, not another architecture-only accuracy contest. Our three confirmed innovations are:

1. **Noise-robust prediction:** compare the same recording in original, noise-added, and noise-added-then-enhanced forms. This paired design keeps the dog, breed, sex, vocalization, and label unchanged while varying audio quality.
2. **Generalization to unseen dogs:** use official test sets containing dogs absent from training, and test Husky-to-Shiba and Shiba-to-Husky transfer. With only two breeds, this evaluates unseen-dog and cross-breed generalization; it does not prove performance on every dog breed.
3. **Confidence-aware output:** return the predicted affect-related state, the probability of each class, and a reliability decision. If confidence is below a threshold selected on validation data, return “uncertain” rather than forcing a label.

Model comparisons—including MFCC/eGeMAPS, a small log-Mel CNN, general pretrained encoders, and canine-specific Dog2vec—support these innovations but are not presented as separate innovations. As of the literature review dated 2026-10-11, we did not find prior work that evaluates this complete combination on EmotionalCanines. This is a bounded novelty claim, not a claim that no related method exists anywhere.

## Data

The primary dataset will be [EmotionalCanines](https://doi.org/10.1145/3746027.3758286): 1,400 short vocalization sequences from 199 Huskies and Shiba Inus, with separate train/test dogs and three-level arousal and valence labels. The dataset repository is [tmdang1101/EmotionalCanines](https://github.com/tmdang1101/EmotionalCanines), licensed CC BY-NC-SA 4.0.

Audio files and model checkpoints will not be committed. See [data/README.md](data/README.md) for provenance, license, and retrieval instructions.

## Planned models

1. Majority and stratified random baselines.
2. eGeMAPS or MFCC features with logistic regression/SVM.
3. A small CNN trained on log-Mel spectrograms.
4. Frozen pretrained embeddings with the same lightweight prediction head:
   - a human-speech representation (HuBERT or wav2vec 2.0);
   - a general/bioacoustic representation (AVES or BEATs);
   - [Dog2vec](https://doi.org/10.21437/Interspeech.2025-1287), pretrained specifically on canine vocalizations.
5. Probability calibration and an abstention rule on the strongest validated classifier.

The minimum viable comparison uses one model from each representation family. Additional encoders and ordinal-learning heads are stretch experiments, not requirements.

## Evaluation contract

All splits are fixed before model comparison. Augmented versions of a clip remain in the same split as their source.

- **Primary:** macro F1 on the official dog-disjoint test sets.
- **Noise experiment:** paired results on original, noise-added, and enhanced versions at predeclared noise levels.
- **Ordinal quality:** mean absolute class error and quadratic weighted kappa.
- **Reliability:** negative log-likelihood, Brier score, expected calibration error, and risk-coverage curves.
- **Stress tests:** background noise, gain change, compression/resampling, and cross-breed transfer.
- **Analysis:** per-class confusion matrices, bootstrap confidence intervals, severe-error counts, and reviewed examples of correct, incorrect, and abstained predictions.

We will report Husky and Shiba results separately as well as pooled results. Accuracy is secondary because class distributions differ.

## Current status

The [December 2 progress review](planning/progress_review_2026-12-02.md) lists
Ruoxi's recent commits, the integration status, and the remaining evidence gaps.
Before presenting, run `python code/demo_check.py --profile demo`; source-only
checks use `--profile source` and do not require downloaded model files.

- **Progress snapshot (2026-11-15):** the data audit, honest baselines, frozen
  wav2vec 2.0 comparison, and real-model confidence integration are implemented.
  The strongest official point estimates are now 0.535 macro F1 for arousal
  (AVES-bio) and 0.472 for valence (richer acoustic ExtraTrees), but neither
  paired improvement interval excludes zero. With the predeclared 20%
  maximum validation error and at least 20 retained clips, neither arousal nor
  valence has a qualifying confidence threshold; all 200 official predictions
  are therefore returned as uncertain. Temperature scaling did not improve
  official-test NLL. This negative result is retained rather than weakened after
  looking at test labels.
- [x] Project scope and scientific claim refined.
- [x] Initial field review and evidence matrix completed.
- [x] Primary dataset and license verified.
- [x] Leakage-safe evaluation protocol specified.
- [x] Reproducible environment and data audit (2026-10-18; issues documented below).
- [x] Honest majority, random, MFCC-linear, and small Log-Mel CNN baselines (2026-10-27).
- [x] Validation-only calibration, reliability metrics, and reliable/uncertain output tooling (synthetic-score verification, 2026-11-03).
- [x] Frozen human-speech representation comparison using wav2vec 2.0 Base (2026-11-15).
- [x] Frozen bioacoustic representation comparison using AVES-bio (2026-11-15).
- [ ] Canine-specific Dog2vec comparison in a compatible isolated fairseq environment.
- [x] Reproducible paired wind classification and breed-transfer evaluation (Cici, December 2; per-clip outputs and declared intervals in `results/cici_stress_evaluation/`).
- [x] Real-model score export, calibrated confidence evaluation, and uncertain-output results (2026-11-15; strict policy abstains on all official clips).
- [x] Richer acoustic feature/model iteration (2026-11-15; valence point estimate improved to 0.472, but its paired improvement interval includes zero; arousal did not improve).
- [x] Final five-fold accuracy iteration and runnable target-specific model (2026-11-23).
- [ ] Robustness, ablations, and error analysis.
- [x] Browser recording/upload demo and presentation/report drafts (December 1).
- [ ] Final rehearsal, full local model inference check, and numerical evidence audit for the stress-test claims.

## Repository map

```text
README.md                         Project snapshot
research/field_review.md          Prior work, limitations, and research gap
research/experiment_blueprint.md  Frozen protocol and success criteria
planning/weekly_github_plan.md    Weekly branches, PRs, and deliverables
data/README.md                    Dataset provenance and retrieval
code/                             Reproducible audit and paired-audio pipeline
results/                          Audits, small tables, and figures
poster/                           Presentation artifact and checkpoints
report/                           Two-page report
```

## Responsible AI use

Pretrained audio models are part of the scientific method. Generative AI tools may assist with literature triage, code scaffolding, tests, debugging, and documentation, but every citation will be checked against its source, every experiment will be reproducible from code, and both team members must understand all submitted work. AI-generated labels will not be treated as ground truth. No secrets, private recordings, unavailable datasets, or large generated artifacts will be committed.

## Research documentation

- [Field review and evidence matrix](research/field_review.md)
- [Confirmed innovation and measurement plan](research/innovation_plan.md)
- [Experiment blueprint](research/experiment_blueprint.md)
- [Weekly GitHub plan](planning/weekly_github_plan.md)
- [Team responsibilities and contribution ledger](planning/team_contributions.md)


## First executable contribution (Cici)

The [data audit and paired noise pipeline](code/README.md) now provides executable
WAV quality checks, label counts, duplicate checks, source hashes, and reproducible
original/noisy/enhanced audio conditions. Follow its setup and test commands.
The current enhancer is a spectral-subtraction control using known added noise;
AI enhancement and classification comparisons remain planned experiments.

## Week 2 data checkpoint

The full 1,400-clip release was audited on 2026-10-18. Every file decoded, but
the audit found five groups of bitwise-equivalent decoded audio. Two groups cross
the official Shiba train/test boundary, three groups carry conflicting labels,
and one group falls into both categories.
The predeclared resolution removes train-side leakage before fitting and retains
the official test set for the primary score with a duplicate-sensitivity analysis.
See [the Week 2 audit record](results/week2_data_audit.md) for exact IDs, hashes,
class counts, audio QA, and the paired 10 dB / 0 dB smoke example.

## Week 3 baseline checkpoint

The fixed clip-level validation split contains 956 fit and 239 validation clips;
the 200 official test clips remain untouched during selection. On the official
unseen-dog test, the MFCC linear SVM is the strongest current baseline, with
pooled macro F1 of **0.490 for arousal** and **0.419 for valence**. The three-seed
small Log-Mel CNN reaches 0.424 ± 0.064 and 0.354 ± 0.026, so the initial deep
baseline does not beat the simpler model. This negative result is retained rather
than hidden. See the [generated Week 3 record](results/week3_baselines/README.md)
for the exact split, selection trace, per-breed metrics, confusion matrices, and
reproduction command.

## Week 6 confidence checkpoint

The same frozen MFCC SVM is used for class-score export, temperature calibration,
threshold selection, and official-test inference. Its 956 training IDs, 119
calibration IDs, 120 threshold-selection IDs, and 200 official test IDs are
disjoint. At the predeclared 20% validation-error limit, no threshold retains the
minimum 20 clips for either target, so the honest confidence-aware output is
`uncertain` for all official examples. See the
[Week 6 result](results/week6_confidence/README.md), policies, prediction examples,
and risk-coverage figure. A looser policy must be specified from validation
evidence rather than chosen to improve the already-viewed official result.

## Richer acoustic model iteration

A validation-only search combined MFCCs with multi-scale Log-Mel statistics,
temporal dynamics, temporal pooling, and the known breed indicator. It selected
a strongly regularized linear SVM for arousal and ExtraTrees for valence. On the
official unseen-dog test, arousal remained effectively unchanged at **0.485**
macro F1 versus 0.490, while valence rose from 0.419 to **0.472**. The paired
95% bootstrap interval for the valence difference is -0.033 to +0.137, so this
is promising but not yet clear evidence of a stable improvement. See the
[richer-model experiment](results/week6_improved_models/README.md). Further
model iterations must not repeatedly use the official labels for selection.

## Frozen wav2vec 2.0 checkpoint

The planned human-speech representation comparison uses the 94M-parameter
wav2vec 2.0 Base encoder without fine-tuning. Layer, temporal pooling, breed
metadata, and the linear-head regularization are selected on development
validation. Official unseen-dog macro F1 is **0.507 for arousal** and **0.439
for valence**, versus 0.490 and 0.419 for the Week 3 MFCC SVM. Both paired
improvement intervals include zero, and wav2vec valence remains below the richer
acoustic ExtraTrees result of 0.472. See the
[pretrained representation experiment](results/week6_pretrained/README.md).
Downloaded weights and the 98 MB embedding cache are excluded from Git.

## Frozen AVES-bio checkpoint

The animal-vocalization representation comparison uses the official AVES-bio
TorchAudio model, with embeddings computed one clip at a time to avoid its
documented waveform-padding effect. Validation selects layer 6 mean+standard-
deviation pooling with breed metadata for arousal. Official unseen-dog arousal
macro F1 reaches a new best point estimate of **0.535**, with severe two-level
errors reduced to 8.5%. Valence reaches **0.439**, below the richer acoustic
ExtraTrees result of 0.472. The arousal paired improvement interval versus the
Week 3 MFCC SVM is -0.025 to +0.113, so the gain remains promising rather than
conclusive. See the [AVES-bio experiment](results/week6_aves_bio/README.md).
The 369 MB weights and 98 MB local cache are ignored.

## Final accuracy iteration and runnable model

The final development comparison used five-fold stratified CV rather than one
validation split. An AVES layer-3 RBF SVM was the most stable valence candidate
(0.437 ± 0.009 fold macro F1), but its frozen official result was 0.465 accuracy
and 0.462 macro F1—below the earlier richer-acoustic ExtraTrees result of 0.480
accuracy and 0.472 macro F1. This negative transfer result is preserved in the
[full final-selection record](results/final_selection/README.md).

For the presentation demo, the runnable [final target-specific model](results/final_model/README.md)
therefore uses the strongest already-observed point estimate for each target:
AVES-bio arousal (0.535 accuracy/macro F1) and richer-acoustic valence (0.480
accuracy, 0.472 macro F1). Since several official iterations have been viewed,
these are explicitly exploratory best point estimates, not a pristine final-test
guarantee. The local bundle and one-WAV CLI are reproducible without committing
audio, caches, weights, or fitted estimators.


## Cici's reproduced stress-test evidence (December 2)

The [complete evaluation record](results/cici_stress_evaluation/README.md) now
provides generating code, 4,400 per-clip predictions, per-breed confusion/recall
metrics, duplicate-weighted sensitivity, and 5,000-replicate class-stratified
paired bootstrap intervals. It keeps the Week 3 MFCC/SVM fixed at C=0.01.

At 0 dB wind, pooled macro F1 falls by **0.094 arousal** and **0.117 valence**;
the oracle enhancement control recovers **0.081 valence F1**, with a paired 95%
interval **+0.018 to +0.145**. Cross-breed valence F1 is **0.297 Husky→Shiba**
and **0.315 Shiba→Husky**. These point estimates match the earlier report draft;
see [the comparison](results/cici_stress_evaluation/comparison_to_report.md) for
the declared new interval method and accurate attribution. This is a
reproducibility contribution, not new test-set model selection or evidence of
reliability across all dogs. Raw audio and generated WAVs remain ignored.


## Background-noise training result (Cici, December 3)

The [completed augmentation study](results/cici_noise_augmentation/README.md)
compares the same MFCC/SVM trained on clean audio versus originals plus 10/0 dB
mixtures, with separate wind/rain/engine source recordings for training,
validation, and testing. The protocol was frozen before training and each
augmented source kept one total unit of SVM training weight.

On the 200 official clips, mean noisy **arousal macro F1 rises from 0.356 to
0.445** (paired 95% interval for the +0.089 difference: +0.054 to +0.123).
Clean arousal F1 changes from 0.490 to 0.506. Valence does not benefit: mean
noisy F1 changes from 0.406 to 0.396. The validation-only rule selected
augmented arousal and clean-only valence before official inference.

This improves the baseline's measured noise robustness, not necessarily the
AVES/ExtraTrees final model. See [interpretation and trained-model reuse](results/cici_noise_augmentation/INTERPRETATION.md)
for the trade-offs and scope. No browser/demo model was replaced automatically.
