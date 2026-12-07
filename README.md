# Bark Beyond Identity

**Auditing and Improving Cross-Dog Generalization in Canine Vocal Affect Recognition**

Ruoxi Zhao and Cici Zeng · Columbia University · STAT UN3108 Applied Deep Learning and AI, Fall 2026

[Final presentation](poster/bark_beyond_identity_final_presentation.pdf) · [Two-page report](report/zhao_zeng_bark_beyond_identity_2page_report.pdf) · [Live demo](https://ruoxi1012.github.io/stat3108-final-project/)

## Introduction

How well can models predict arousal and valence from vocalizations of dogs they have never heard? We extend Dang et al.'s *EmotionalCanines* benchmark, which introduced behavior- and context-based annotations for 1,400 clips from 199 Siberian Huskies and Shiba Inus. [EmotionalCanines paper](https://doi.org/10.1145/3746027.3758286)

## Research contributions

We extend the paper's MFCC + SVM baseline with three experiments that test where affect predictions break down.

- **Generalization across dogs and breeds.** We audit the official held-out-dog split for exact audio overlap and test transfer in both breed directions. Valence macro F1 fell from **0.469 to 0.297** for the Husky-trained model and from **0.417 to 0.315** for the Shiba-trained model when tested on the other breed. [Breed-transfer results](results/cici_stress_evaluation/README.md#breed-transfer)
- **Paired noise and enhancement tests.** We compare matched reference, wind-added, and enhanced versions of the same 200 clips. At 0 dB, macro F1 dropped by **0.094 for arousal** and **0.117 for valence**. An oracle enhancer given the added noise track recovered 0.081 valence F1 (paired 95% CI +0.018 to +0.145). [Paired wind results](results/cici_stress_evaluation/README.md#paired-wind-changes-pooled-official-test)
- **Validation-based abstention.** We test whether a frozen MFCC–SVM can retain at least 20 validation clips at no more than 20% observed error. No confidence threshold qualified, so the policy retained **0 of 200** official test clips per target. Temperature scaling slightly worsened official negative log-likelihood. [Confidence results](results/week6_confidence/README.md)

## Live demo

Open the [browser demo](https://ruoxi1012.github.io/stat3108-final-project/), choose a breed, and record or upload a WAV. First use downloads about 200 MB of models. Audio stays in the browser, and clips accepted by the dog-audio screen receive uncalibrated research scores. The screen skipped 40/40 fresh non-dog clips and 53/200 benchmark dog clips. [Local setup](web_demo/README.md) · [Screening evidence](results/dog_audio_gate/README.md)

## Chosen result

We revisit the MFCC + SVM row in [Table 5 of EmotionalCanines](https://kenzhu2000.github.io/papers/acmmm25-dogemo.pdf#page=6). The paper reports held-out-dog arousal accuracy of 49%/46% and valence accuracy of 42%/45% for Husky/Shiba. This baseline gives us a reference for measuring changes under breed and noise shifts and for assessing more complex models.

## GitHub contents

| Location | Contents |
| --- | --- |
| [code/](code/) | Dataset retrieval, feature extraction, training, evaluation, and demo scripts |
| [data/](data/README.md) | Pinned data revision, verified downloads, and dataset licenses |
| [results/](results/) | Metrics, per-clip stress-test predictions, calibration policies, and figures |
| [poster/](poster/) and [report/](report/) | Presentation PDF, speaker notes, and final two-page report |
| [research/](research/) and [tests/](tests/) | Prior work, study protocol, and tests |
| [LICENSE](LICENSE) and [.gitignore](.gitignore) | MIT terms for original project code and exclusions for audio, weights, and local outputs |

Third-party datasets, pretrained models, and dependencies retain their own licenses. See the [data guide](data/README.md) and [demo setup](web_demo/README.md) for attribution and terms.

## Investigation details

The [data audit](results/week2_data_audit.md) found five exact-duplicate groups, including two spanning the official train/test boundary. We excluded five training rows and retained all 200 official test clips. Development used 956 fit clips and 239 validation clips, stratified by breed and joint label. Public dog and source IDs are unavailable for grouping development clips.

We compared majority and stratified-random controls, MFCC classifiers, a log-Mel CNN, richer acoustic features, and frozen wav2vec 2.0 and AVES-bio representations. Macro F1 is the primary metric, and breed-specific accuracy enables comparison with the paper. A frozen MFCC–SVM supports paired 10 dB and 0 dB wind tests, cross-breed evaluation, and a separate validation-based confidence diagnostic. [Study protocol](research/experiment_blueprint.md)

## Reproduction steps

Use Python 3.12 and the [pinned dependencies](requirements.txt). The core study runs on CPU without a GPU. Data and optional pretrained weights require downloads. Keep a few GB of free disk space for dependencies, the paired WAVs, and any embedding caches.

```bash
git clone https://github.com/Ruoxi1012/stat3108-final-project.git
cd stat3108-final-project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python code/retrieve_data.py --noise-dir data/external/esc50
python code/audio_pipeline.py audit \
  --root data/raw/EmotionalCanines --output results/local/audit
```

The pinned release triggers audit exit code 1 for known duplicate and label issues. Inspect `results/local/audit/audit.json` before continuing and confirm the expected 1,195 eligible training and 200 test clips. The [complete reproduction guide](code/README.md#reproduce-the-study) gives executable commands for baselines, breed and wind tests, calibration, frozen representations, and the final model bundle.

## Results and insights

On the same-breed official tests, our adapted MFCC–SVM reached 44%/51% arousal and 48%/42% valence accuracy for Husky/Shiba, calculated from the saved confusion matrices. All four scores are within six percentage points of Table 5 under our duplicate exclusions and fixed linear classifier. [Breed-specific metrics](results/cici_stress_evaluation/summary.csv) · [Report correction note](report/README.md#accuracy-correction)

On 200 official clips, MFCC–SVM reached 0.490 arousal / 0.419 valence macro F1, ahead of the small CNN (0.424 / 0.354, averaged over three seeds). AVES-bio arousal (0.535) and acoustic ExtraTrees valence (0.472) led their targets. Both paired 95% gain intervals versus MFCC–SVM include zero. [Baselines](results/week3_baselines/README.md) · [Final models](results/final_model/README.md)

The core rerun writes tables, confusion matrices, and paired comparisons under `results/local/`. The stress evaluation includes 4,400 prediction rows and 5,000 clip-bootstrap replicates. The separate [noise-augmentation follow-up](https://github.com/Ruoxi1012/stat3108-final-project/tree/ea74cb0d01bb415bd8d2dce09cb4892c05e8a688/results/cici_noise_augmentation) is archived at the revision cited in the report.

## Conclusion

The strongest observed models depended on the target, and breed transfer, wind, and abstention exposed different failure modes. The official benchmark was inspected across iterations, so the best scores are exploratory. The labels represent human judgments of behavior and context. More breeds, dog and source IDs, and a fresh grouped holdout would support stronger claims about generalization and reliability.

## References

- Dang, Wang, Lekhak, and Zhu. [EmotionalCanines](https://doi.org/10.1145/3746027.3758286), ACM Multimedia 2025. [Dataset](https://github.com/tmdang1101/EmotionalCanines/tree/6b73c5fce55fc132e97db6a76899f8594a955f59).
- Baevski et al. [wav2vec 2.0](https://arxiv.org/abs/2006.11477), NeurIPS 2020. Hagiwara. [AVES](https://doi.org/10.1109/ICASSP49357.2023.10095642), ICASSP 2023.
- Piczak. [ESC-50](https://doi.org/10.1145/2733373.2806390), ACM Multimedia 2015. Guo et al. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html), ICML 2017.
- [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) and [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) support the demo. See the [report bibliography](report/zhao_zeng_bark_beyond_identity_2page_report.pdf) and [dependency pins](requirements.txt) for additional references and software versions.

## Acknowledgements

This work was completed for Columbia University's Applied Deep Learning and AI course. Ruoxi led study design, baselines, and representation experiments ([model PR](https://github.com/Ruoxi1012/stat3108-final-project/pull/5)). Cici led data QA, confidence tooling, reproducible stress evaluation, and the dog-audio check ([data PR](https://github.com/Ruoxi1012/stat3108-final-project/pull/3), [confidence PR](https://github.com/Ruoxi1012/stat3108-final-project/pull/6), [stress PR](https://github.com/Ruoxi1012/stat3108-final-project/pull/7), [screening PR](https://github.com/Ruoxi1012/stat3108-final-project/pull/9)). OpenAI Codex assisted with coding, tests, and documentation. [Contribution ledger](planning/team_contributions.md) · [Commit history](https://github.com/Ruoxi1012/stat3108-final-project/commits/main/)
