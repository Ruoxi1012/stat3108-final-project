# Project progress review — December 2, 2026

This review uses fetched GitHub history: `main` at `1a8bf6a` and
`ruoxi/honest-baselines` at `ba5194a`. Dates below use America/New_York.
It distinguishes original author contributions from integration work.

## What Ruoxi completed

| Date | Commit | Work and evidence |
|---|---|---|
| Oct 27 | [83b05e4](https://github.com/Ruoxi1012/stat3108-final-project/commit/83b05e4) | Implemented fixed-split majority/random, MFCC-linear, and small CNN baselines. |
| Oct 27 | [2108cfc](https://github.com/Ruoxi1012/stat3108-final-project/commit/2108cfc) | Recorded real baseline results, per-breed metrics, confusion matrices, and a figure. |
| Nov 8 | [c5da9bf](https://github.com/Ruoxi1012/stat3108-final-project/commit/c5da9bf) | Synchronized Cici's confidence work into her experiment branch. |
| Nov 15 | [0148b50](https://github.com/Ruoxi1012/stat3108-final-project/commit/0148b50) | Tested calibration/abstention using real frozen-model scores and disjoint data partitions. |
| Nov 15 | [4cc47a0](https://github.com/Ruoxi1012/stat3108-final-project/commit/4cc47a0) | Compared richer acoustic features and ExtraTrees against the earlier baseline. |
| Nov 15 | [46f7158](https://github.com/Ruoxi1012/stat3108-final-project/commit/46f7158) | Tested frozen human-speech wav2vec features. |
| Nov 15 | [ca6a120](https://github.com/Ruoxi1012/stat3108-final-project/commit/ca6a120) | Tested frozen AVES-bio animal-sound features. |
| Nov 23 | [a80cadb](https://github.com/Ruoxi1012/stat3108-final-project/commit/a80cadb) | Completed the final model comparison, target-specific model wrapper, and model card. |
| Dec 1 | [178a1d6](https://github.com/Ruoxi1012/stat3108-final-project/commit/178a1d6) | Added a browser demo for the frozen model. |
| Dec 1 | [ba5194a](https://github.com/Ruoxi1012/stat3108-final-project/commit/ba5194a) | Added microphone recording, conversion to WAV, and automatic analysis. |
| Dec 1 | [328c528](https://github.com/Ruoxi1012/stat3108-final-project/commit/328c528) | Published demo entry plus presentation/report PDFs on main. |
| Dec 1 | [4ded3fb](https://github.com/Ruoxi1012/stat3108-final-project/commit/4ded3fb), [f6376dc](https://github.com/Ruoxi1012/stat3108-final-project/commit/f6376dc) | Refreshed the temporary demo address and documented recording. |
| Dec 2 | [1a8bf6a](https://github.com/Ruoxi1012/stat3108-final-project/commit/1a8bf6a) | Restored the latest public demo link. |

Additional Oct 27 commits document reproduction and average the stochastic
baseline across seeds. Earlier research and data-audit contributions remain in
the team ledger. These are real commits attributed to Ruoxi, not work attributed
to Cici by this integration.

## What the recorded results mean in plain language

- The first small CNN did not beat a simpler MFCC/SVM classifier.
- AVES-bio gave the best observed arousal point estimate: macro F1 **0.535**.
- Rich acoustic features plus ExtraTrees gave the best observed valence point
  estimate: macro F1 **0.472**. See [the final model card](../results/final_model/model_card.json).
- Both improvement intervals include zero, so the team cannot claim a clear
  statistical improvement. Several official-test results have been inspected;
  the final choices are exploratory best point estimates.
- The strict confidence rule found no qualifying threshold and abstained on
  **all 200 official clips**. The browser demo displays uncalibrated research
  scores from the final wrapper, not verified reliable probabilities.
- This review reads checked-in evidence. It does not rerun model fitting or
  independently confirm the reported scientific numbers.

## What this continuation adds

1. Integrates Ruoxi's code/results/demo branch with the newer main-branch
   presentation materials without replacing either person's commit history.
2. Tests the real WAV-upload HTTP path with synthetic audio and an injected fake
   predictor, including invalid input, busy-model, and error-recovery behavior.
3. Fixes a dropped-connection failure when a model produces non-finite scores.
4. Adds `python code/demo_check.py`: offline source/dependency checks, explicit
   missing-local-model diagnostics, and AVES encoder/config checksum checks.
5. Updates the demo instructions to use the same checkout and a repeatable
   pre-presentation check.

## What still needs evidence before submission

- Real inference rehearsal on the machine hosting the demo. The ignored fitted
  model, AVES weights/config, and raw data are not included in this checkout.
  A fake-model HTTP test does not establish real prediction quality.
- Recover the numerical noise/cross-breed results and generating code behind
  the final report's plots and exact stress-test claims. The fetched branches
  include the plots and PDF/text claims, but not their generating script and
  per-clip stress-test exports. No missing numbers were fabricated here.
- Confirm the final speaking slot and rehearse the ten-minute presentation.
  The course record lists December 8/10 presentation sessions, December 13
  report, and December 15 repository submission.
- Dog2vec, a non-oracle denoiser, and new-breed reliability remain limitations or
  optional future work unless the team supplies additional verified evidence.

AI assistance: Codex inspected history, integrated branches, implemented the
checks/tests, and drafted this evidence summary. Both teammates remain
responsible for understanding and reviewing the submitted work.


## Later December 2 follow-up: stress-test reproduction completed

The missing generating/evidence pipeline identified in the initial review is
now supplied by Cici's `code/stress_evaluation.py`. After hash-verified retrieval,
the real-data run reproduced the report's headline noise and cross-breed point
estimates. See [the complete results](../results/cici_stress_evaluation/README.md)
and [the comparison to the older draft](../results/cici_stress_evaluation/comparison_to_report.md).
The declared class-stratified interval differs slightly from the earlier
unavailable interval implementation. Local baseline data is now present; final
AVES/demo model assets and a real final-model rehearsal remain pending. This
follow-up preserves the initial review as a dated record of what was missing.
