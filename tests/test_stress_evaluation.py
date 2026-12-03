import copy
from pathlib import Path
import sys
import unittest
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
from stress_evaluation import (CONDITIONS, align_pairs, bootstrap_indices, compare,
                               duplicate_weights, evaluate)


class StressTests(unittest.TestCase):
    def test_stratified_paired_bootstrap_preserves_counts_and_identity(self):
        labels = np.asarray([0, 0, 0, 1, 1, 2])
        indices = bootstrap_indices(labels, 50)
        np.testing.assert_array_equal(indices, bootstrap_indices(labels, 50))
        for sample in labels[indices]:
            np.testing.assert_array_equal(np.bincount(sample, minlength=3), [3, 2, 1])
        result = compare(labels, labels, labels, indices)
        self.assertEqual(result, {'macro_f1_delta': 0., 'ci_low': 0., 'ci_high': 0.})

    def test_perfect_improvement_and_weighted_duplicate_sensitivity(self):
        labels = np.asarray([0, 0, 1, 2])
        rows = [{'audio_id': name} for name in ('a', 'b', 'c', 'd')]
        audit = {'duplicates': [[{'audio_id': 'a'}, {'audio_id': 'b'}]]}
        weights = duplicate_weights(rows, audit)
        np.testing.assert_array_equal(weights, [.5, .5, 1, 1])
        guess = np.asarray([0, 1, 1, 2])
        indices = bootstrap_indices(labels, 50)
        result = evaluate(labels, guess, rows, indices, weights)
        expected = f1_score(labels, guess, average='macro', sample_weight=weights)
        self.assertAlmostEqual(result['duplicate_weighted_macro_f1'], expected)
        improvement = compare(labels, labels, 2-labels, indices)
        self.assertGreater(improvement['ci_low'], 0)
        self.assertEqual(sum(sum(row) for row in result['confusion_matrix']), 4)

    def test_pair_alignment_uses_source_ids_not_input_order(self):
        official = [{'audio_id': name, 'breed': 'husky', 'split': 'test', 'arousal': 'Low',
                     'valence': 'Neutral', 'sha256': name+'hash'} for name in ('a', 'b')]
        derived = [{**row, 'condition': condition, 'source_sha256': row['sha256'],
                    'requested_snr_db': 10, 'noise_sha256': 'wind'}
                   for condition in CONDITIONS for row in official]
        aligned = align_pairs(list(reversed(derived)), official, 10, 'wind')
        self.assertEqual([row['audio_id'] for row in aligned['noisy']], ['a', 'b'])
        for kind in ('missing', 'repeated', 'labels', 'split', 'source', 'noise', 'snr'):
            broken = copy.deepcopy(derived)
            if kind == 'missing': broken.pop()
            elif kind == 'repeated': broken.append(copy.deepcopy(broken[0]))
            elif kind == 'labels': broken[0]['arousal'] = 'High'
            elif kind == 'split': broken[0]['split'] = 'train'
            elif kind == 'source': broken[0]['source_sha256'] = 'different'
            elif kind == 'noise': broken[0]['noise_sha256'] = 'different'
            elif kind == 'snr': broken[0]['requested_snr_db'] = 0
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                align_pairs(broken, official, 10, 'wind')


if __name__ == '__main__':
    unittest.main()
