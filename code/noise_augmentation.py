"""Train a predeclared noise-augmented MFCC/SVM and compare with clean training."""
import argparse
import hashlib
import json
from math import gcd
from pathlib import Path
import platform
import subprocess

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.signal import resample_poly
from sklearn.metrics import f1_score

from audio_pipeline import mix_noise, read_audio as decode_noise
from baselines import (TARGET_LABELS, build_features, classical_model, encode_labels,
                       fixed_split, load_manifest, mfcc_summary, read_audio, sha256)
from noise_bank import CATEGORIES, validate_bank
from stress_evaluation import bootstrap_indices, compare, duplicate_weights, evaluate, write_csv
from improved_baselines import sampled_macro_f1

SEED = 3108
C = .01
SNRS = (10, 0)
ARMS = ('clean_only', 'noise_augmented')
CONDITIONS = ('clean',) + tuple(f'{category}_{snr}db' for category in CATEGORIES for snr in SNRS)


def stable_seed(source_id, name):
    return int.from_bytes(hashlib.sha256(f'{SEED}:{source_id}:{name}'.encode()).digest()[:8], 'big')


def training_matrix(rows, clean, noisy, arm, target):
    if arm not in ARMS or any(r['split'] != 'train' or r['model_status'] != 'include' for r in rows):
        raise ValueError('fit only eligible training sources using a declared arm')
    labels = encode_labels(rows, target)
    if clean.shape[0] != len(rows) or not np.isfinite(clean).all():
        raise ValueError('training features do not match source rows')
    if arm == 'clean_only':
        return clean, labels, np.ones(len(rows))
    if noisy.shape != (len(rows), 2, clean.shape[1]) or not np.isfinite(noisy).all():
        raise ValueError('each augmented source requires its two finite noisy variants')
    # Source-major order preserves labels, with one unit of total SVM weight/source.
    features = np.concatenate((clean[:, None, :], noisy), axis=1).reshape(-1, clean.shape[1])
    return features, np.repeat(labels, 3), np.full(3 * len(rows), 1/3)


def fit_arm(rows, clean, noisy, arm, target):
    x, y, weights = training_matrix(rows, clean, noisy, arm, target)
    model = classical_model('MFCC linear SVM', C)
    model.fit(x, y, linearsvc__sample_weight=weights)
    return model


def select_arm(scores):
    baseline, candidate = scores['clean_only'], scores['noise_augmented']
    clean_delta = candidate['clean'] - baseline['clean']
    noisy_delta = np.mean([candidate[c] - baseline[c] for c in CONDITIONS[1:]])
    qualifies = clean_delta >= -.02 - 1e-12 and noisy_delta > 0
    return {'recommended_arm': 'noise_augmented' if qualifies else 'clean_only',
            'clean_validation_delta': float(clean_delta), 'mean_noisy_validation_delta': float(noisy_delta),
            'rule': 'mean noisy validation F1 improves; clean validation F1 drops no more than 0.02',
            'validation_scores': scores}


def verify_partitions(fit_ids, validation_ids, official_ids):
    groups = list(map(set, (fit_ids, validation_ids, official_ids)))
    if any(len(group) != len(ids) for group, ids in zip(groups, (fit_ids, validation_ids, official_ids))):
        raise ValueError('source IDs must be unique within each partition')
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('source clips cross fit, validation, or official-test partitions')


def read_bank(bank, directory):
    rows = validate_bank(bank)
    loaded = {}
    for record in rows:
        path = Path(directory) / record['filename']
        if sha256(path) != record['sha256']:
            raise ValueError('noise checksum differs from the frozen bank')
        rate, audio, _ = decode_noise(path)
        divisor = gcd(16000, rate)
        loaded[record['filename']] = resample_poly(audio, 16000//divisor, rate//divisor)
    return loaded


def noisy_features(rows, role, bank, loaded, assignments):
    options = [r for r in bank['files'] if r['role'] == role]
    features = []
    for index, row in enumerate(rows):
        audio = read_audio(row['path'])
        variants = []
        choices = [(snr, options[stable_seed(row['audio_id'], f'train-choice-{snr}') % len(options)])
                   for snr in SNRS] if role == 'train' else [
                       (snr, next(r for r in options if r['category'] == category))
                       for category in CATEGORIES for snr in SNRS]
        for snr, record in choices:
            seed = stable_seed(row['audio_id'], f"{role}:{record['filename']}:{snr}")
            reference, mixture, added, gain = mix_noise(audio, loaded[record['filename']], snr, seed)
            achieved = float(10*np.log10(np.mean(reference**2)/np.mean((mixture-reference)**2)))
            variants.append(mfcc_summary(mixture))
            assignments.append({'source_id': row['audio_id'], 'source_split': row['split'],
                                'noise_role': role, 'noise_file': record['filename'],
                                'noise_source_id': record['src_file'], 'snr_db': snr,
                                'achieved_snr_db': achieved, 'seed': seed, 'common_gain': gain})
        features.append(variants)
        if (index+1) % 200 == 0: print(f'{role}: mixed {index+1}/{len(rows)} sources', flush=True)
    return np.asarray(features)


def macro(labels, guesses):
    return float(f1_score(labels, guesses, labels=(0, 1, 2), average='macro', zero_division=0))


def plot(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, target in zip(axes, TARGET_LABELS):
        for arm, offset, color in [('clean_only', -.18, '#7a8fa6'), ('noise_augmented', .18, '#2a6f97')]:
            rows = [next(r for r in summary if r['target']==target and r['arm']==arm
                         and r['condition']==condition and r['test_breed']=='pooled') for condition in CONDITIONS]
            ax.bar(np.arange(7)+offset, [r['macro_f1'] for r in rows], width=.36, color=color,
                   label=arm.replace('_', ' '))
        ax.set_xticks(np.arange(7), [c.replace('_', '\n') for c in CONDITIONS], fontsize=8)
        ax.set_title(target.capitalize()); ax.set_ylim(0, .8); ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Official-test macro F1'); axes[1].legend(frameon=False)
    fig.suptitle('Clean training vs noise-augmented training — unseen ESC-50 noise sources')
    fig.tight_layout(); fig.savefig(output/'comparison.png', dpi=180); plt.close(fig)


def report(summary, deltas, selection):
    lines = ['# Background-noise training experiment', '',
             'Frozen MFCC/SVM comparison with source-disjoint train/validation/test noise.',
             'The selection rule was saved before official inference. Both arms are reported.', '',
             '## Validation-only recommendation', '', '| Target | Recommended training | Clean F1 change | Mean noisy F1 change |',
             '|---|---|---:|---:|']
    for target, record in selection.items():
        lines.append(f"| {target} | {record['recommended_arm']} | {record['clean_validation_delta']:+.3f} | {record['mean_noisy_validation_delta']:+.3f} |")
    lines += ['', '## Official test (200 clips; new noise-source recordings)', '',
              '| Target | Condition | Clean-only training F1 | Noise-augmented training F1 | Change | Paired 95% CI |',
              '|---|---|---:|---:|---:|---|']
    for target in TARGET_LABELS:
        for condition in CONDITIONS:
            values = {r['arm']: r['macro_f1'] for r in summary if r['target']==target
                      and r['condition']==condition and r['test_breed']=='pooled'}
            delta = next(r for r in deltas if r['target']==target and r['condition']==condition and r['test_breed']=='pooled')
            lines.append(f"| {target} | {condition} | {values['clean_only']:.3f} | {values['noise_augmented']:.3f} | {delta['macro_f1_delta']:+.3f} | {delta['ci_low']:+.3f} to {delta['ci_high']:+.3f} |")
    lines += ['', '## Mean across six noisy conditions (paired by original source)', '',
              '| Target | Change | Paired 95% CI |', '|---|---:|---|']
    for row in deltas:
        if row['condition']=='mean_noisy' and row['test_breed']=='pooled':
            lines.append(f"| {row['target']} | {row['macro_f1_delta']:+.3f} | {row['ci_low']:+.3f} to {row['ci_high']:+.3f} |")
    lines += ['', '![Training comparison](comparison.png)', '', '## Reproduce', '', '```bash',
              'python code/noise_bank.py',
              'python code/noise_augmentation.py --manifest results/local/cici-audit/manifest.json \\',
              '  --audit results/local/cici-audit/audit.json --bank results/local/noise-bank.json \\',
              '  --noise-directory data/external/cici-noise-bank \\',
              '  --output results/cici_noise_augmentation --local-output results/local/cici-noise-augmentation',
              '```', '', 'The pinned dog-audio retrieval and audit commands are in `data/README.md`.',
              'Use fresh output/local paths and a new noise-bank output path for a new run.', '',
              '## Evidence and limits', '',
              '- Protocol: `research/noise_augmentation_protocol.md`, frozen before training.',
              '- `selection.json`: disjoint development IDs, scores and recommendation written before official inference.',
              '- `predictions.csv`: all validation and official class predictions from both training arms.',
              '- `summary.csv`: pooled/per-breed metrics, class recall/confusion matrices and duplicate-weighted sensitivity.',
              '- `paired_differences.csv`: paired clip-bootstrap comparisons, including noisy-condition mean.',
              '- `noise_bank.json` and `noise_assignments.csv`: fixed revision, file hashes and disjoint source IDs, SNR and gain.',
              '- `run.json`: exact inputs, script hash, versions, fixed model settings and local model-bundle hash.',
              '- Each augmented training source has total SVM weight one; originals and derivatives never cross development partitions.',
              '- Shared peak limiting accompanies noise mixing; the gain/noise effects are not isolated.',
              '- Same noise categories occur in all roles, but source recordings are different. Three test noise files cannot establish universal robustness.',
              '- Confidence intervals resample clips, not dogs. Public dog/source IDs are unavailable.',
              '- The official split has been inspected in earlier work: these are exploratory confirmations.',
              '- These classifiers are not calibrated, do not replace the final demo automatically, and are not veterinary advice.',
              '- An improved noisy score can coexist with worse clean performance; keep the trade-off visible.', '',
              'Codex assisted Cici with implementation, execution and tests. Both teammates should review the experiment.', '']
    return '\n'.join(lines)


def run(args):
    output, local = Path(args.output), Path(args.local_output)
    if output.exists() or local.exists(): raise ValueError('experiment output directories must be fresh')
    eligible, official = load_manifest(args.manifest)
    official = sorted(official, key=lambda r:r['audio_id'])
    audit = json.loads(Path(args.audit).read_text())
    bank = json.loads(Path(args.bank).read_text())
    loaded = read_bank(bank, args.noise_directory)
    fit_ids, validation_ids = fixed_split(eligible)
    verify_partitions(fit_ids, validation_ids, [r['audio_id'] for r in official])
    for row in eligible+official:
        if sha256(row['path']) != row['sha256']: raise ValueError('source audio changed since audit')
    ids, mfcc, _ = build_features(eligible+official, args.cache, sha256(args.manifest))
    lookup = {str(audio_id):index for index,audio_id in enumerate(ids)}
    if len(lookup)!=len(eligible)+len(official) or set(lookup)!={r['audio_id'] for r in eligible+official}:
        raise ValueError('cache IDs differ from current audited sources')
    x = mfcc[[lookup[r['audio_id']] for r in eligible]]
    fit = np.asarray([r['audio_id'] in set(fit_ids) for r in eligible])
    validation = ~fit
    validation_rows = [r for r, keep in zip(eligible, validation) if keep]
    fit_rows = [r for r, keep in zip(eligible, fit) if keep]
    output.mkdir(parents=True); local.mkdir(parents=True)
    assignments, predictions, validation_scores, selection = [], [], {}, {}
    training_noisy = noisy_features(eligible, 'train', bank, loaded, assignments)
    validation_noisy = noisy_features(validation_rows, 'validation', bank, loaded, assignments)
    development_inputs = {'clean':x[validation], **dict(zip(CONDITIONS[1:], validation_noisy.transpose(1,0,2)))}

    def save_predictions(role, rows, target, arm, condition, guesses):
        for row, label, guess in zip(rows, encode_labels(rows,target), guesses):
            predictions.append({'source_id':row['audio_id'], 'evaluation':role, 'breed':row['breed'],
                                'target':target, 'arm':arm, 'condition':condition,
                                'true_class':int(label), 'predicted_class':int(guess)})

    for target in TARGET_LABELS:
        scores = {}
        for arm in ARMS:
            model = fit_arm(fit_rows, x[fit], training_noisy[fit], arm, target)
            scores[arm] = {}
            for condition, features in development_inputs.items():
                guesses = model.predict(features)
                scores[arm][condition] = macro(encode_labels(validation_rows,target), guesses)
                save_predictions('validation', validation_rows,target,arm,condition,guesses)
        validation_scores[target]=scores
        selection[target]=select_arm(scores)
    frozen = {'selection':selection, 'fit_ids':fit_ids, 'validation_ids':validation_ids,
              'rule_frozen_before_official_inference':True, 'C':C, 'seed':SEED,
              'protocol_sha256':sha256(Path(__file__).resolve().parents[1]/'research/noise_augmentation_protocol.md')}
    (output/'selection.json').write_text(json.dumps(frozen,indent=2)+'\n')
    print('Validation decisions frozen:', json.dumps({t:r['recommended_arm'] for t,r in selection.items()}), flush=True)
    # Only now generate official-test mixtures or run any official inference.
    test_noisy=noisy_features(official,'test',bank,loaded,assignments)
    test_inputs={'clean':mfcc[[lookup[r['audio_id']] for r in official]],
                 **dict(zip(CONDITIONS[1:],test_noisy.transpose(1,0,2)))}
    weights=duplicate_weights(official,audit)
    groups={'pooled':np.ones(len(official),dtype=bool),
            **{b:np.asarray([r['breed']==b for r in official]) for b in ('husky','shiba')}}
    models, summary, differences={},[],[]
    for target in TARGET_LABELS:
        y=encode_labels(official,target)
        guessed={}
        for arm in ARMS:
            model=fit_arm(eligible,x,training_noisy,arm,target);models[target,arm]=model
            for condition,features in test_inputs.items():
                guesses=model.predict(features);guessed[arm,condition]=guesses
                save_predictions('official_test',official,target,arm,condition,guesses)
                for breed,mask in groups.items():
                    indices=bootstrap_indices(y[mask],5000,SEED)
                    rows=[r for r,keep in zip(official,mask) if keep]
                    summary.append({'target':target,'arm':arm,'condition':condition,'test_breed':breed,
                                    **evaluate(y[mask],guesses[mask],rows,indices,weights[mask])})
        for breed,mask in groups.items():
            indices=bootstrap_indices(y[mask],5000,SEED)
            for condition in CONDITIONS:
                differences.append({'target':target,'condition':condition,'test_breed':breed,
                                    **compare(y[mask],guessed['noise_augmented',condition][mask],
                                              guessed['clean_only',condition][mask],indices)})
            replicated=[]
            point=[]
            for condition in CONDITIONS[1:]:
                augmented,baseline=guessed['noise_augmented',condition][mask],guessed['clean_only',condition][mask]
                point.append(macro(y[mask],augmented)-macro(y[mask],baseline))
                replicated.append(sampled_macro_f1(y[mask],augmented,indices)-sampled_macro_f1(y[mask],baseline,indices))
            low,high=np.quantile(np.mean(replicated,axis=0),(.025,.975))
            differences.append({'target':target,'condition':'mean_noisy','test_breed':breed,
                                'macro_f1_delta':float(np.mean(point)),'ci_low':float(low),'ci_high':float(high)})
    bundle=local/'models.joblib';joblib.dump(models,bundle,compress=3)
    (output/'noise_bank.json').write_text(json.dumps(bank,indent=2)+'\n')
    for name,rows in [('predictions',predictions),('summary',summary),('paired_differences',differences),('noise_assignments',assignments)]:
        write_csv(output/f'{name}.csv',rows)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    metadata={'code_revision':revision,'script_sha256':sha256(__file__),'manifest_sha256':sha256(args.manifest),
              'audit_sha256':sha256(args.audit),'bank_sha256':sha256(args.bank),'C':C,'seed':SEED,
              'training_sources':len(eligible),'fit_sources':len(fit_rows),'validation_sources':len(validation_rows),
              'official_sources':len(official),'augmented_rows_per_source':3,'svm_weight_per_augmented_row':1/3,
              'local_models_sha256':sha256(bundle),'selection_sha256':sha256(output/'selection.json'),
              'official_ids':[r['audio_id'] for r in official], 'bootstrap_replicates':5000,
              'noise_snr_db':list(SNRS),'versions':{'python':platform.python_version(),'numpy':np.__version__,
              'scipy':scipy.__version__,'scikit_learn':sklearn.__version__},
              'limitations':'Exploratory fixed-policy MFCC/SVM study, three held-out noise files, clip-level intervals; not a final demo replacement.'}
    (output/'run.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    plot(summary,output)
    (output/'README.md').write_text(report(summary,differences,selection))
    print(f'Completed training and evaluation; {len(predictions)} predictions saved to {output}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True);parser.add_argument('--audit',required=True)
    parser.add_argument('--bank',required=True);parser.add_argument('--noise-directory',required=True)
    parser.add_argument('--cache',default='results/local/cici-stress-features.npz')
    parser.add_argument('--output',default='results/cici_noise_augmentation')
    parser.add_argument('--local-output',default='results/local/cici-noise-augmentation')
    run(parser.parse_args())
