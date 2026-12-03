# Background-noise training experiment

Frozen MFCC/SVM comparison with source-disjoint train/validation/test noise.
The selection rule was saved before official inference. Both arms are reported.

## Validation-only recommendation

| Target | Recommended training | Clean F1 change | Mean noisy F1 change |
|---|---|---:|---:|
| arousal | noise_augmented | -0.001 | +0.080 |
| valence | clean_only | -0.027 | -0.006 |

## Official test (200 clips; new noise-source recordings)

| Target | Condition | Clean-only training F1 | Noise-augmented training F1 | Change | Paired 95% CI |
|---|---|---:|---:|---:|---|
| arousal | clean | 0.490 | 0.506 | +0.016 | -0.040 to +0.074 |
| arousal | wind_10db | 0.431 | 0.528 | +0.097 | +0.031 to +0.162 |
| arousal | wind_0db | 0.399 | 0.491 | +0.092 | +0.025 to +0.157 |
| arousal | rain_10db | 0.348 | 0.448 | +0.100 | +0.043 to +0.160 |
| arousal | rain_0db | 0.236 | 0.305 | +0.069 | +0.020 to +0.119 |
| arousal | engine_10db | 0.376 | 0.482 | +0.106 | +0.048 to +0.161 |
| arousal | engine_0db | 0.346 | 0.414 | +0.068 | +0.014 to +0.122 |
| valence | clean | 0.419 | 0.407 | -0.012 | -0.068 to +0.044 |
| valence | wind_10db | 0.441 | 0.439 | -0.002 | -0.057 to +0.054 |
| valence | wind_0db | 0.425 | 0.436 | +0.011 | -0.046 to +0.068 |
| valence | rain_10db | 0.386 | 0.365 | -0.022 | -0.088 to +0.045 |
| valence | rain_0db | 0.384 | 0.302 | -0.083 | -0.153 to -0.015 |
| valence | engine_10db | 0.414 | 0.438 | +0.023 | -0.033 to +0.078 |
| valence | engine_0db | 0.385 | 0.398 | +0.013 | -0.049 to +0.076 |

## Mean across six noisy conditions (paired by original source)

| Target | Change | Paired 95% CI |
|---|---:|---|
| arousal | +0.089 | +0.054 to +0.123 |
| valence | -0.010 | -0.042 to +0.022 |

![Training comparison](comparison.png)

## Reproduce

```bash
python code/noise_bank.py
python code/noise_augmentation.py --manifest results/local/cici-audit/manifest.json \
  --audit results/local/cici-audit/audit.json --bank results/local/noise-bank.json \
  --noise-directory data/external/cici-noise-bank \
  --output results/cici_noise_augmentation --local-output results/local/cici-noise-augmentation
```

The pinned dog-audio retrieval and audit commands are in `data/README.md`.
Use fresh output/local paths and a new noise-bank output path for a new run.

## Evidence and limits

- Protocol: `research/noise_augmentation_protocol.md`, frozen before training.
- `selection.json`: disjoint development IDs, scores and recommendation written before official inference.
- `predictions.csv`: all validation and official class predictions from both training arms.
- `summary.csv`: pooled/per-breed metrics, class recall/confusion matrices and duplicate-weighted sensitivity.
- `paired_differences.csv`: paired clip-bootstrap comparisons, including noisy-condition mean.
- `noise_bank.json` and `noise_assignments.csv`: fixed revision, file hashes and disjoint source IDs, SNR and gain.
- `run.json`: exact inputs, script hash, versions, fixed model settings and local model-bundle hash.
- Each augmented training source has total SVM weight one; originals and derivatives never cross development partitions.
- Shared peak limiting accompanies noise mixing; the gain/noise effects are not isolated.
- Same noise categories occur in all roles, but source recordings are different. Three test noise files cannot establish universal robustness.
- Confidence intervals resample clips, not dogs. Public dog/source IDs are unavailable.
- The official split has been inspected in earlier work: these are exploratory confirmations.
- These classifiers are not calibrated, do not replace the final demo automatically, and are not veterinary advice.
- An improved noisy score can coexist with worse clean performance; keep the trade-off visible.

Codex assisted Cici with implementation, execution and tests. Both teammates should review the experiment.
