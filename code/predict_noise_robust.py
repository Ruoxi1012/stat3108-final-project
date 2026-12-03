"""Run validation-selected noise-study baselines on a 16 kHz WAV (research only)."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from baselines import TARGET_LABELS, mfcc_summary, read_audio, sha256


def predict(bundle_path, run_path, selection_path, audio_path):
    run = json.loads(Path(run_path).read_text())
    if sha256(bundle_path) != run['local_models_sha256']:
        raise ValueError('local model bundle does not match the recorded training run')
    if sha256(selection_path) != run['selection_sha256']:
        raise ValueError('selection record differs from the frozen validation decision')
    selection = json.loads(Path(selection_path).read_text())['selection']
    # Only use a locally generated trusted bundle; joblib can execute code on load.
    models = joblib.load(bundle_path)
    features = mfcc_summary(read_audio(audio_path))[None, :]
    output = {}
    for target, labels in TARGET_LABELS.items():
        arm = selection[target]['recommended_arm']
        if arm not in ('clean_only', 'noise_augmented'):
            raise ValueError('unknown selected training arm')
        model = models[target, arm]
        classes = np.asarray(model.classes_)
        if not np.array_equal(classes, [0, 1, 2]):
            raise ValueError('classifier class order differs from the declared target labels')
        scores = model.decision_function(features)
        distribution = softmax(scores, axis=1)[0]
        if not np.isfinite(distribution).all():
            raise ValueError('classifier returned non-finite scores')
        label = int(model.predict(features)[0])
        output[target] = {'prediction': labels[label], 'training_arm': arm,
                          'uncalibrated_score_distribution': dict(zip(labels, distribution.tolist())),
                          'status': 'research_output_only'}
    return {'predictions': output, 'warning': 'MFCC/SVM study models, not the AVES/ExtraTrees demo. '
            'Scores are uncalibrated and do not establish reliable emotion or veterinary findings.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', default='results/local/cici-noise-augmentation/models.joblib')
    parser.add_argument('--run', default='results/cici_noise_augmentation/run.json')
    parser.add_argument('--selection', default='results/cici_noise_augmentation/selection.json')
    parser.add_argument('--audio', required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.bundle, args.run, args.selection, args.audio), indent=2, allow_nan=False))
