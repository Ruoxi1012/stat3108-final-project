# Team Responsibilities and Contribution Ledger

Last updated: **2026-12-07**

This file makes individual ownership visible while preserving peer review and shared understanding. It records completed work using Git commit evidence and assigns the next concrete deliverables. Responsibilities may change through a reviewed pull request rather than silently.

## Public submission history

| Member | Milestone | Git evidence |
| --- | --- | --- |
| Ruoxi Zhao | October research questions, prior work, and evaluation design | [PR #2](https://github.com/Ruoxi1012/stat3108-final-project/pull/2) |
| Ruoxi Zhao | October–November baselines, frozen representations, and model iterations | [Baseline results](https://github.com/Ruoxi1012/stat3108-final-project/commit/2108cfc) · [PR #5](https://github.com/Ruoxi1012/stat3108-final-project/pull/5) |
| Ruoxi Zhao | December browser deployment and final report | [Pages deployment](https://github.com/Ruoxi1012/stat3108-final-project/commit/ea06285) · [PR #10](https://github.com/Ruoxi1012/stat3108-final-project/pull/10) |
| Cici Zeng | October reproducible data audit and paired noise generation | [PR #3](https://github.com/Ruoxi1012/stat3108-final-project/pull/3) |
| Cici Zeng | November calibration, abstention, and leakage checks | [PR #6](https://github.com/Ruoxi1012/stat3108-final-project/pull/6) |
| Cici Zeng | December stress-test reproduction and dog-audio screening | [PR #7](https://github.com/Ruoxi1012/stat3108-final-project/pull/7) · [PR #9](https://github.com/Ruoxi1012/stat3108-final-project/pull/9) |

The entries below preserve the earlier project checkpoints.

## Ruoxi Zhao

### Completed contributions

- Defined the three confirmed innovations and their bounded claims.
- Wrote the literature review, evidence matrix, and research-gap analysis.
- Designed the unseen-dog, cross-breed, paired-noise, and confidence-aware evaluation protocol.
- Added the weekly GitHub plan and dataset governance documentation.
- Implemented the fixed development split, MFCC linear baselines, and the
  three-seed small Log-Mel CNN.
- Ran the first real official unseen-dog experiment and retained the finding
  that the small CNN does not beat the MFCC linear SVM.
- Generated per-breed metrics, ordinal metrics, confusion matrices, selection
  traces, and a presentation-ready baseline figure.

Git evidence:

- `836f3c5` — `docs: define confirmed project innovations`
- `d329015` — `research: add evidence review and evaluation protocol`
- `5944fa0` — `chore: add weekly plan and data governance`
- `83b05e4` — `feat: add leakage-aware baseline experiment`
- `c8745d0` — `docs: explain honest baseline reproduction`
- `b68e590` — `fix: average stochastic baseline across seeds`
- `2108cfc` — `exp: record honest Week 3 baseline results`
- Pull request: [#2](https://github.com/Ruoxi1012/stat3108-final-project/pull/2)
- Pull request: [#5](https://github.com/Ruoxi1012/stat3108-final-project/pull/5)

### Primary next responsibilities

- Run official unseen-dog and Husky-to-Shiba/Shiba-to-Husky evaluations without test-set tuning.
- Add bootstrap confidence intervals and the official-test duplicate-sensitivity analysis.
- Compare model performance on original, noise-added, and enhanced audio produced by the shared pipeline.
- Produce confidence intervals, confusion matrices, and presentation-ready generalization/robustness figures.

Working branch: `ruoxi/honest-baselines` (Week 3, awaiting peer review)

## Cici Zeng

### Completed contributions

- Added pinned dependencies for the audio pipeline.
- Implemented the reproducible audio audit and paired noise-generation pipeline.
- Added tests for SNR, provenance, and audit failures.
- Documented the pipeline and excluded generated artifacts from Git.

Git evidence:

- `2e5364a` — `chore: add pinned audio pipeline dependencies`
- `bf16c0d` — `feat: add reproducible data audit and paired noise pipeline`
- `b69f9f7` — `test: verify SNR, provenance, and audit failures`
- `3ba59ee` — `docs: explain data QA and paired noise controls`
- `26ed191` — `chore: exclude generated audio, audits, and Python caches`
- `60132f9` — `docs: record Cici's first executable contribution`
- Pull request: [#3](https://github.com/Ruoxi1012/stat3108-final-project/pull/3)
- Pull request: [#6](https://github.com/Ruoxi1012/stat3108-final-project/pull/6)

### Primary next responsibilities

- Extend the paired pipeline with a reproducible audio-enhancement method and safety checks on original recordings.
- Integrate the completed confidence interface with frozen real-model per-clip scores.
- Evaluate calibration and abstention on the official test without fitting on calibration clips.
- Prepare demo examples covering reliable, incorrect, and uncertain predictions.

Working branch: create a task-specific `cici/...` branch for each new unit of work.

## Shared responsibilities

- Review each other's pull requests and run the documented smoke tests before approval.
- Understand and be able to explain every submitted method, result, and limitation.
- Jointly select final claims after reviewing confidence intervals and failure cases.
- Rehearse the 10-minute presentation and share speaking and Q&A responsibilities.
- Keep secrets, raw audio, checkpoints, and generated artifacts out of Git.

## Week 2 checkpoint

Pull request [#4](https://github.com/Ruoxi1012/stat3108-final-project/pull/4)
merged the AI-assisted Week 2 checkpoint: a full-dataset audit, explicit duplicate and conflicting-label
findings, aggregate audio QA, selective paired-audio generation, a licensed
wind-noise smoke example at 10 dB and 0 dB, documentation updates, and a
presentation draft.

## Week 3 checkpoint prepared for review

The `ruoxi/honest-baselines` branch contains the first real model experiment.
All eight tests pass. The strongest official-test result is the MFCC linear SVM
(arousal macro F1 0.490; valence 0.419); the small CNN is weaker and has visible
seed variance. Cici should run the documented reproduction or smoke tests,
review the fixed split and no-test-tuning logic, and confirm that both members
can explain the negative CNN result before merge.

## Contribution rule

A branch name alone is not evidence of contribution. Each contribution must end in a small, explainable commit and a pull request that identifies the question answered, files changed, verification command, result, and remaining limitation.

## Cici checkpoint — 2026-11-03

Implemented temperature calibration and reliability metrics, tie-aware
validation-selected abstention, and a CLI for fitting policies and producing
class probabilities plus reliable/uncertain output. Tests exercise disjoint
calibration/selection IDs, training overlap, model mismatch, absent qualifying
thresholds, and label-free inference. See `code/CONFIDENCE.md` for reproduction.
This is executable infrastructure tested on synthetic scores, not a new real-data
result. Ruoxi's baseline branch is preserved; exporting held-out scores from the
same frozen classifier is the next integration dependency. AI assistance: Codex.


## December 2 integration checkpoint (Cici)

Merged Ruoxi's `ruoxi/honest-baselines` history into a new integration branch
based on current `main`, preserving her original commits. Added demo preflight,
HTTP/WAV regression tests, and a recoverable response for invalid model scores.
See [the progress review](progress_review_2026-12-02.md) for Ruoxi's newer model,
confidence, and browser-demo commits, plus the outstanding rehearsal/evidence
items. This is integration/testing work with Codex assistance, not newly trained
models or a rerun of the recorded experiments.


## Cici's substantive stress-evaluation contribution — December 2

- Implemented fixed-revision retrieval with verification of all 1,400 audio
  objects and the licensed wind clip, including safe retries/atomic writes.
- Implemented and ran frozen MFCC/SVM cross-breed evaluation and paired 10/0 dB
  wind/noise-enhancement tests, with training-only fitting and no test-set tuning.
- Added class-stratified paired bootstrap intervals, duplicate-weighted test
  sensitivity, per-breed recalls/confusion matrices, and source/label alignment
  checks. The output includes 4,400 per-clip predictions and two generated plots.
- Added tests that recompute the numerical claims from the exported predictions.
- Documented how the rerun reproduces Ruoxi's earlier headline point estimates
  without claiming authorship of her original model work or inventing novelty.

Evidence: `code/retrieve_data.py`, `code/stress_evaluation.py`, the three new
retrieval/evaluation/evidence test modules, and `results/cici_stress_evaluation/`.
Reproduction steps and a suggested explanation for Cici's presentation are in
that result directory. Codex assisted; both members remain responsible for
reviewing and understanding the work. No raw audio or fitted model is committed.
