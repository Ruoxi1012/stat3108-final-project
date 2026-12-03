"""Recompute checked-in claims from public-ID prediction exports, without audio."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import f1_score

RESULTS = Path(__file__).resolve().parents[1] / 'results/cici_stress_evaluation'


def table(name):
    with (RESULTS / name).open(newline='') as handle:
        return list(csv.DictReader(handle))


class RecordedStressEvidenceTests(unittest.TestCase):
    def test_official_ids_are_disjoint_and_expected_exclusions_are_preserved(self):
        run = json.loads((RESULTS / 'run.json').read_text())
        self.assertEqual(len(run['train_ids']), 1195)
        self.assertEqual(len(run['official_test_ids']), 200)
        self.assertFalse(set(run['train_ids']) & set(run['official_test_ids']))
        for audio_id in ('husky_train_00291', 'husky_train_00577', 'husky_train_00572',
                         'shiba_train_00238', 'shiba_train_00421'):
            self.assertNotIn(audio_id, run['train_ids'])
        self.assertEqual(run['C'], .01)
        self.assertEqual(run['bootstrap_samples'], 5000)

    def test_all_summary_f1_values_recompute_from_predictions(self):
        predictions = table('predictions.csv')
        for summary in table('summary.csv'):
            selected = [row for row in predictions
                        if all(row[key] == summary[key] for key in ('target', 'train_breed', 'condition', 'snr_db'))
                        and (summary['test_breed'] == 'pooled' or row['test_breed'] == summary['test_breed'])]
            with self.subTest(target=summary['target'], condition=summary['condition'], breed=summary['test_breed']):
                self.assertEqual(len(selected), int(summary['n']))
                self.assertEqual(len({row['audio_id'] for row in selected}), len(selected))
                actual = f1_score([int(row['true_class']) for row in selected],
                                  [int(row['predicted_class']) for row in selected],
                                  labels=(0, 1, 2), average='macro', zero_division=0)
                self.assertAlmostEqual(actual, float(summary['macro_f1']), places=12)

    def test_paired_deltas_match_summary_and_achieved_snr(self):
        summary = table('summary.csv')
        for delta in table('paired_differences.csv'):
            changed, reference = delta['comparison'].split(' minus ')
            def score(condition):
                return float(next(row['macro_f1'] for row in summary
                                  if row['target'] == delta['target'] and row['test_breed'] == delta['test_breed']
                                  and row['snr_db'] == delta['snr_db'] and row['condition'] == condition
                                  and row['train_breed'] == 'pooled'))
            self.assertAlmostEqual(score(changed)-score(reference), float(delta['macro_f1_delta']), places=12)
        conditions = table('audio_conditions.csv')
        self.assertEqual(len(conditions), 400)
        np.testing.assert_allclose([float(r['achieved_snr_db']) for r in conditions],
                                   [float(r['requested_snr_db']) for r in conditions], atol=1e-10)
        self.assertEqual(len({r['noise_sha256'] for r in conditions}), 1)


if __name__ == '__main__':
    unittest.main()
