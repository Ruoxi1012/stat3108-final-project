import copy
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from noise_augmentation import (ARMS,CONDITIONS,select_arm,stable_seed,
                                training_matrix,verify_partitions)
from noise_bank import validate_bank


class AugmentationTests(unittest.TestCase):
    def test_each_source_keeps_one_unit_of_training_weight_and_correct_labels(self):
        rows=[{'audio_id':f'train_{i}','split':'train','model_status':'include','arousal':label}
              for i,label in enumerate(('Low','Medium','High'))]
        clean=np.arange(12,dtype=float).reshape(3,4)
        noisy=np.stack((clean+1,clean-1),axis=1)
        x,y,weight=training_matrix(rows,clean,noisy,'noise_augmented','arousal')
        self.assertEqual(x.shape,(9,4))
        np.testing.assert_array_equal(y,[0,0,0,1,1,1,2,2,2])
        np.testing.assert_allclose(weight.reshape(3,3).sum(1),[1,1,1])
        np.testing.assert_array_equal(x[::3],clean)
        for field,value in [('split','test'),('model_status','exclude')]:
            wrong=copy.deepcopy(rows);wrong[0][field]=value
            with self.assertRaises(ValueError):
                training_matrix(wrong,clean,noisy,'noise_augmented','arousal')

    def test_validation_rule_rejects_clean_harm_or_no_noisy_improvement(self):
        baseline={condition:.5 for condition in CONDITIONS}
        better={condition:.6 for condition in CONDITIONS};better['clean']=.48
        scores={'clean_only':baseline,'noise_augmented':better}
        self.assertEqual(select_arm(scores)['recommended_arm'],'noise_augmented')
        better['clean']=.479
        self.assertEqual(select_arm(scores)['recommended_arm'],'clean_only')
        better.update({condition:.5 for condition in CONDITIONS})
        self.assertEqual(select_arm(scores)['recommended_arm'],'clean_only')

    def test_source_partitions_and_noise_roles_cannot_overlap(self):
        verify_partitions(['fit'],['val'],['official'])
        for fit,val,test in [(['x'],['x'],['test']),(['fit'],['val'],['fit']),(['fit','fit'],['val'],['test'])]:
            with self.assertRaises(ValueError):verify_partitions(fit,val,test)
        bank=json.loads((ROOT/'research/noise_bank.json').read_text())
        validate_bank(bank)
        for field in ('src_file','sha256'):
            wrong=copy.deepcopy(bank);wrong['files'][3][field]=wrong['files'][0][field]
            with self.assertRaises(ValueError):validate_bank(wrong)

    def test_seeds_are_stable_and_condition_specific(self):
        self.assertEqual(stable_seed('source','train10'),stable_seed('source','train10'))
        self.assertNotEqual(stable_seed('source','train10'),stable_seed('source','test10'))


if __name__=='__main__':unittest.main()
