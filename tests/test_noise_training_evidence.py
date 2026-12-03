import csv
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from noise_augmentation import CONDITIONS,select_arm
from noise_bank import validate_bank
RESULTS=ROOT/'results/cici_noise_augmentation'


def table(name):
    with (RESULTS/name).open(newline='') as handle:return list(csv.DictReader(handle))


class NoiseEvidenceTests(unittest.TestCase):
    def test_selection_is_recomputed_from_validation_predictions_only(self):
        predictions=table('predictions.csv')
        selection=json.loads((RESULTS/'selection.json').read_text())
        self.assertTrue(selection['rule_frozen_before_official_inference'])
        self.assertFalse(set(selection['fit_ids']) & set(selection['validation_ids']))
        self.assertEqual(len(selection['fit_ids']),956)
        self.assertEqual(len(selection['validation_ids']),239)
        for target,record in selection['selection'].items():
            scores={}
            for arm in ('clean_only','noise_augmented'):
                scores[arm]={}
                for condition in CONDITIONS:
                    rows=[r for r in predictions if r['evaluation']=='validation' and r['target']==target
                          and r['arm']==arm and r['condition']==condition]
                    self.assertEqual({r['source_id'] for r in rows},set(selection['validation_ids']))
                    scores[arm][condition]=f1_score([int(r['true_class']) for r in rows],
                        [int(r['predicted_class']) for r in rows],labels=(0,1,2),average='macro',zero_division=0)
            self.assertEqual(select_arm(scores)['recommended_arm'],record['recommended_arm'])
            self.assertEqual(scores,record['validation_scores'])

    def test_official_metrics_and_paired_changes_match_saved_predictions(self):
        predictions=table('predictions.csv');summary=table('summary.csv')
        for record in summary:
            rows=[r for r in predictions if r['evaluation']=='official_test'
                  and all(r[k]==record[k] for k in ('target','arm','condition'))
                  and (record['test_breed']=='pooled' or r['breed']==record['test_breed'])]
            self.assertEqual(len(rows),int(record['n']))
            self.assertEqual(len({r['source_id'] for r in rows}),len(rows))
            actual=f1_score([int(r['true_class']) for r in rows],[int(r['predicted_class']) for r in rows],
                            labels=(0,1,2),average='macro',zero_division=0)
            self.assertAlmostEqual(actual,float(record['macro_f1']),places=12)
        for delta in table('paired_differences.csv'):
            def difference(condition):
                arms={r['arm']:float(r['macro_f1']) for r in summary if r['target']==delta['target']
                      and r['test_breed']==delta['test_breed'] and r['condition']==condition}
                return arms['noise_augmented']-arms['clean_only']
            actual=np.mean([difference(c) for c in CONDITIONS[1:]]) if delta['condition']=='mean_noisy' else difference(delta['condition'])
            self.assertAlmostEqual(actual,float(delta['macro_f1_delta']),places=12)

    def test_noise_sources_and_augmented_snr_are_verified(self):
        bank=json.loads((RESULTS/'noise_bank.json').read_text());validate_bank(bank)
        by_file={r['filename']:r for r in bank['files']}
        rows=table('noise_assignments.csv')
        for row in rows:
            self.assertEqual(row['noise_source_id'],by_file[row['noise_file']]['src_file'])
            self.assertEqual(row['noise_role'],by_file[row['noise_file']]['role'])
            if row['noise_role'] in ('train','validation'):self.assertEqual(row['source_split'],'train')
            else:self.assertEqual(row['source_split'],'test')
        np.testing.assert_allclose([float(r['snr_db']) for r in rows],[float(r['achieved_snr_db']) for r in rows],atol=1e-10)


if __name__=='__main__':unittest.main()
