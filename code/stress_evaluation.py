"""Frozen MFCC/SVM breed-transfer and paired-wind evaluation; no model search."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from audio_pipeline import pairs
from baselines import (TARGET_LABELS, build_features, classical_model, encode_labels,
                       load_manifest, metric_values, mfcc_summary, read_audio, sha256)
from improved_baselines import sampled_macro_f1

SEED = 3108
CONDITIONS = ('original', 'noisy', 'enhanced', 'original_enhanced')
FROZEN_C = .01


def bootstrap_indices(labels, samples=5000, seed=SEED):
    labels = np.asarray(labels)
    if samples < 1 or labels.ndim != 1 or not len(labels) or not np.isin(labels, (0, 1, 2)).all():
        raise ValueError('nonempty class indices and positive bootstrap samples required')
    rng = np.random.default_rng(seed)
    # Same class counts on every replicate; identical indices for paired deltas.
    groups = [np.flatnonzero(labels == value) for value in (0, 1, 2)]
    return np.concatenate([rng.choice(group, (samples, len(group)), replace=True)
                           for group in groups if len(group)], axis=1)


def duplicate_weights(rows, audit):
    """Each exact test-audio group has total weight one; retain conflicting labels."""
    weights = {row['audio_id']: 1.0 for row in rows}
    for group in audit['duplicates']:
        present = [row['audio_id'] for row in group if row['audio_id'] in weights]
        for audio_id in present:
            weights[audio_id] = 1 / len(present)
    return np.asarray([weights[row['audio_id']] for row in rows])


def align_pairs(derived, official, snr_db, noise_sha):
    expected = {row['audio_id']: row for row in official}
    grouped = {condition: {} for condition in CONDITIONS}
    for row in derived:
        source = expected.get(row['audio_id'])
        condition = row['condition']
        if source is None or condition not in grouped or row['audio_id'] in grouped[condition]:
            raise ValueError('unexpected or repeated paired source/condition')
        if any(row[key] != source[key] for key in ('breed', 'split', 'arousal', 'valence')) or row['split'] != 'test':
            raise ValueError('paired condition changed source label, breed, or official split')
        if row['source_sha256'] != source['sha256'] or row['noise_sha256'] != noise_sha:
            raise ValueError('paired source/noise provenance mismatch')
        if row['requested_snr_db'] != snr_db:
            raise ValueError('paired SNR mismatch')
        grouped[condition][row['audio_id']] = row
    if any(set(group) != set(expected) for group in grouped.values()):
        raise ValueError('each official source needs all four paired conditions')
    return {condition: [group[row['audio_id']] for row in official]
            for condition, group in grouped.items()}


def interval(values):
    return [float(value) for value in np.quantile(values, (.025, .975))]


def evaluate(labels, predicted, rows, indices, weights):
    scores = sampled_macro_f1(labels, predicted, indices)
    metrics = metric_values(labels, predicted)
    metrics['macro_f1'] = float(f1_score(labels, predicted, labels=(0, 1, 2), average='macro', zero_division=0))
    return {'n': len(rows), **metrics, 'ci_low': interval(scores)[0], 'ci_high': interval(scores)[1],
            'duplicate_weighted_macro_f1': float(f1_score(labels, predicted, labels=(0, 1, 2),
                                                         average='macro', sample_weight=weights, zero_division=0)),
            'recall_by_class': recall_score(labels, predicted, labels=(0, 1, 2), average=None, zero_division=0).tolist(),
            'confusion_matrix': confusion_matrix(labels, predicted, labels=(0, 1, 2)).tolist()}


def compare(labels, changed, reference, indices):
    delta = (f1_score(labels, changed, labels=(0, 1, 2), average='macro', zero_division=0)
             - f1_score(labels, reference, labels=(0, 1, 2), average='macro', zero_division=0))
    values = sampled_macro_f1(labels, changed, indices) - sampled_macro_f1(labels, reference, indices)
    low, high = interval(values)
    return {'macro_f1_delta': float(delta), 'ci_low': low, 'ci_high': high}


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def plot_results(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, target in zip(axes, TARGET_LABELS):
        for snr, offset in ((10, -.035), (0, .035)):
            selected = [next(row for row in summary if row['target'] == target and row['train_breed'] == 'pooled'
                             and row['test_breed'] == 'pooled' and row['snr_db'] == snr and row['condition'] == condition)
                        for condition in CONDITIONS]
            x = np.arange(4) + offset
            y = np.asarray([r['macro_f1'] for r in selected])
            bounds = np.asarray([[max(0, r['macro_f1'] - r['ci_low']), max(0, r['ci_high'] - r['macro_f1'])]
                                 for r in selected]).T
            ax.errorbar(x, y, yerr=bounds, marker='o', capsize=3, label=f'{snr} dB')
        ax.set_xticks(np.arange(4), ['Matched\nreference', 'Added\nwind', 'Wind then\nenhanced', 'Reference\nenhanced'])
        ax.set_title(target.capitalize()); ax.set_ylim(0, .8); ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Official-test macro F1'); axes[1].legend(frameon=False)
    fig.suptitle('Frozen MFCC/SVM wind stress test — class-stratified 95% clip-bootstrap intervals')
    fig.tight_layout(); fig.savefig(output / 'robustness.png', dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, target in zip(axes, TARGET_LABELS):
        matrix = np.asarray([[next(r['macro_f1'] for r in summary if r['target'] == target
                                  and r['train_breed'] == train and r['test_breed'] == test and r['condition'] == 'released')
                              for test in ('husky', 'shiba')] for train in ('husky', 'shiba')])
        image = ax.imshow(matrix, vmin=0, vmax=.65, cmap='Blues')
        for (i, j), value in np.ndenumerate(matrix): ax.text(j, i, f'{value:.3f}', ha='center', va='center')
        ax.set_xticks([0, 1], ['Husky test', 'Shiba test']); ax.set_yticks([0, 1], ['Husky train', 'Shiba train'])
        ax.set_title(target.capitalize())
    fig.colorbar(image, ax=list(axes), label='Macro F1', shrink=.8)
    fig.suptitle('Breed transfer with fixed C=0.01 — no test-set model selection')
    fig.savefig(output / 'cross_breed.png', dpi=170, bbox_inches='tight'); plt.close(fig)


def report(summary, deltas, args):
    lines = ['# Reproduced breed-transfer and paired-wind evaluation', '',
             'Generated by `code/stress_evaluation.py`. New results from a fixed MFCC/SVM baseline;',
             'not a model search or a retroactive replacement for earlier report numbers.', '',
             '## Breed transfer', '', '| Target | Train | Official test | n | Macro F1 | 95% CI |',
             '|---|---|---|---:|---:|---|']
    for row in summary:
        if row['condition'] == 'released':
            lines.append(f"| {row['target']} | {row['train_breed']} | {row['test_breed']} | {row['n']} | {row['macro_f1']:.3f} | {row['ci_low']:.3f}–{row['ci_high']:.3f} |")
    lines += ['', '## Paired wind changes (pooled official test)', '',
              '| Target | SNR dB | Comparison | Macro F1 change | Paired 95% CI |', '|---|---:|---|---:|---|']
    for row in deltas:
        if row['test_breed'] == 'pooled':
            lines.append(f"| {row['target']} | {row['snr_db']} | {row['comparison']} | {row['macro_f1_delta']:+.3f} | {row['ci_low']:+.3f} to {row['ci_high']:+.3f} |")
    lines += ['', '![Paired wind experiment](robustness.png)', '', '![Breed-transfer matrix](cross_breed.png)', '',
              '## Reproduce', '', '```bash',
              'python code/retrieve_data.py --noise-dir data/external/esc50',
              'python code/audio_pipeline.py audit --root data/raw/EmotionalCanines --output results/local/cici-audit',
              '# The audit intentionally exits 1 for known duplicate/label issues; inspect audit.json.',
              'python code/stress_evaluation.py --manifest results/local/cici-audit/manifest.json \\',
              '  --audit results/local/cici-audit/audit.json --noise data/external/esc50/1-137296-A-16.wav \\',
              f'  --output results/cici_stress_evaluation --pairs-dir data/processed/cici-stress --bootstrap-samples {args.bootstrap_samples}',
              '```', '', 'Use fresh output/pairs directories for a new run; do not overwrite a prior experiment.', '',
              '## Evidence and limitations', '',
              '- `predictions.csv`: public source IDs, labels and predictions for every regime and condition.',
              '- `summary.csv`: full per-breed metrics, recalls, confusion matrices, and duplicate-weighted sensitivity.',
              '- `paired_differences.csv`: aligned comparisons using the same resampled indices on both sides.',
              '- `audio_conditions.csv`: source/noise hashes, achieved SNR, and common-gain records; no audio.',
              '- `run.json`: fixed C, seeds, versions, source hashes, training IDs, and protocol.',
              '- Fit only eligible training rows; never train or select hyperparameters on official clips.',
              '- Common peak limiting means each original reference is matched within its SNR condition.',
              '- Enhancement knows the added-noise profile: an oracle spectral-subtraction control, not an AI denoiser.',
              '- One wind file and two breeds cannot establish general real-world robustness.',
              '- Class-stratified bootstrap resamples clips, not dogs; public dog/source IDs are unavailable.',
              '- Duplicate-weighted F1 gives each exact-audio test group total weight one, retaining conflicting labels.',
              '- Keep all official rows for the primary score. Duplicate sensitivity is a separate point estimate.',
              '- Cross-breed comparisons also include recording-source and label-prior shift.',
              '- Report all conditions and negative findings. No new model/threshold search was performed.',
              '- These are annotated affect-related classes, not verified internal emotion or veterinary advice.', '',
              'AI assistance: Codex implemented this evaluation and tests for Cici; both teammates should review the method.', '']
    return '\n'.join(lines)


def run(args):
    output, pair_root = Path(args.output), Path(args.pairs_dir)
    if output.exists() or pair_root.exists():
        raise ValueError('output and paired-audio directories must be fresh')
    eligible, official = load_manifest(args.manifest)
    official = sorted(official, key=lambda r: r['audio_id'])
    audit = json.loads(Path(args.audit).read_text())
    if audit['modeling_policy']['included_train_clips'] != len(eligible):
        raise ValueError('audit and manifest training counts differ')
    # Validate actual content before reusing any features.
    for row in eligible + official:
        if sha256(row['path']) != row['sha256']:
            raise ValueError(f"audio changed since audit: {row['audio_id']}")
    ids, mfcc, _ = build_features(eligible + official, args.cache, sha256(args.manifest))
    position = {str(audio_id): index for index, audio_id in enumerate(ids)}
    if len(position) != len(eligible) + len(official) or set(position) != {r['audio_id'] for r in eligible + official}:
        raise ValueError('feature cache IDs differ from the audited sources')
    x_train = mfcc[[position[r['audio_id']] for r in eligible]]
    x_test = mfcc[[position[r['audio_id']] for r in official]]
    models, summary, deltas, predictions = {}, [], [], []
    weights = duplicate_weights(official, audit)
    groups = {'pooled': np.ones(len(official), dtype=bool),
              **{breed: np.asarray([r['breed'] == breed for r in official]) for breed in ('husky', 'shiba')}}

    def score(target, train_breed, condition, snr_db, predicted):
        y = encode_labels(official, target)
        for breed, selected in groups.items():
            if train_breed != 'pooled' and breed == 'pooled': continue
            selected_rows = [r for r, keep in zip(official, selected) if keep]
            indices = bootstrap_indices(y[selected], args.bootstrap_samples, args.seed)
            summary.append({'target': target, 'train_breed': train_breed, 'test_breed': breed,
                            'condition': condition, 'snr_db': snr_db,
                            **evaluate(y[selected], predicted[selected], selected_rows, indices, weights[selected])})
        for row, label, guess in zip(official, y, predicted):
            predictions.append({'audio_id': row['audio_id'], 'source_sha256': row['sha256'],
                                'target': target, 'train_breed': train_breed, 'test_breed': row['breed'],
                                'condition': condition, 'snr_db': snr_db, 'true_class': int(label),
                                'predicted_class': int(guess)})

    for target in TARGET_LABELS:
        labels = encode_labels(eligible, target)
        for train_breed in ('pooled', 'husky', 'shiba'):
            fit = np.asarray([train_breed == 'pooled' or r['breed'] == train_breed for r in eligible])
            model = classical_model('MFCC linear SVM', FROZEN_C).fit(x_train[fit], labels[fit])
            models[target, train_breed] = model
            score(target, train_breed, 'released', '', model.predict(x_test))
    noise_sha = sha256(args.noise)
    audio_records = []
    for snr_db in (10, 0):
        print(f'Generating/evaluating paired {snr_db} dB wind', flush=True)
        derived = pairs(args.manifest, args.noise, pair_root / f'snr-{snr_db}', snr_db, args.seed,
                        audio_ids=[r['audio_id'] for r in official])
        aligned = align_pairs(derived, official, snr_db, noise_sha)
        condition_predictions = {}
        for condition, rows in aligned.items():
            features = []
            for row in rows:
                if sha256(row['path']) != row['sha256']: raise ValueError('paired audio checksum mismatch')
                features.append(mfcc_summary(read_audio(row['path'])))
            features = np.stack(features)
            for target in TARGET_LABELS:
                predicted = models[target, 'pooled'].predict(features)
                condition_predictions[target, condition] = predicted
                score(target, 'pooled', condition, snr_db, predicted)
        for row in aligned['noisy']:
            audio_records.append({key: row[key] for key in ('audio_id', 'source_sha256', 'noise_sha256',
                                                            'requested_snr_db', 'achieved_snr_db', 'seed', 'common_gain')})
        for target in TARGET_LABELS:
            y = encode_labels(official, target)
            for breed, selected in groups.items():
                indices = bootstrap_indices(y[selected], args.bootstrap_samples, args.seed)
                for changed, reference in (('noisy', 'original'), ('enhanced', 'noisy'), ('original_enhanced', 'original')):
                    deltas.append({'target': target, 'test_breed': breed, 'snr_db': snr_db,
                                   'comparison': f'{changed} minus {reference}',
                                   **compare(y[selected], condition_predictions[target, changed][selected],
                                             condition_predictions[target, reference][selected], indices)})
    output.mkdir(parents=True)
    for name, records in (('summary', summary), ('predictions', predictions),
                          ('paired_differences', deltas), ('audio_conditions', audio_records)):
        write_csv(output / f'{name}.csv', records)
    try:
        code_revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError): code_revision = 'unavailable'
    metadata = {'model': 'MFCC summary + StandardScaler + class-balanced LinearSVC', 'C': FROZEN_C,
                'seed': args.seed, 'bootstrap_samples': args.bootstrap_samples, 'snr_db': [10, 0],
                'manifest_sha256': sha256(args.manifest), 'audit_sha256': sha256(args.audit),
                'noise_sha256': noise_sha, 'train_ids': [r['audio_id'] for r in eligible],
                'train_counts': dict(Counter(r['breed'] for r in eligible)),
                'official_test_ids': [r['audio_id'] for r in official],
                'code_revision': code_revision, 'script_sha256': sha256(__file__),
                'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                             'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__},
                'bootstrap': 'class-stratified clips; paired deltas share identical sampled indices; not dog-level',
                'training': 'eligible training only; C frozen from Week 3; no official-test tuning',
                'noise': 'same licensed wind file as Week 2; oracle spectral-subtraction enhancement',
                'selection_caveat': 'official test inspected in prior work; exploratory robustness confirmation, not a pristine test estimate'}
    (output / 'run.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    plot_results(summary, output)
    (output / 'README.md').write_text(report(summary, deltas, args))
    print(f'Wrote {len(predictions)} per-clip predictions to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--audit', required=True)
    parser.add_argument('--noise', required=True)
    parser.add_argument('--cache', default='results/local/cici-stress-features.npz')
    parser.add_argument('--pairs-dir', default='data/processed/cici-stress')
    parser.add_argument('--output', default='results/cici_stress_evaluation')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--bootstrap-samples', type=int, default=5000)
    args = parser.parse_args()
    if args.seed != SEED or args.bootstrap_samples < 1:
        parser.error('seed is frozen at 3108; bootstrap-samples must be positive')
    run(args)
