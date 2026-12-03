import json
from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np
from scipy.io import wavfile
from sklearn.svm import LinearSVC

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from baselines import sha256
from predict_noise_robust import predict


class ReusableNoiseModelTests(unittest.TestCase):
    def test_selected_model_inference_and_hash_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            model=LinearSVC(random_state=3108).fit(np.random.default_rng(1).normal(size=(12,82)),np.tile([0,1,2],4))
            models={(target,arm):model for target in ('arousal','valence') for arm in ('clean_only','noise_augmented')}
            bundle=root/'models.joblib';joblib.dump(models,bundle)
            selection=root/'selection.json';selection.write_text(json.dumps({'selection':{
                'arousal':{'recommended_arm':'noise_augmented'},'valence':{'recommended_arm':'clean_only'}}}))
            run=root/'run.json';run.write_text(json.dumps({'local_models_sha256':sha256(bundle),'selection_sha256':sha256(selection)}))
            audio=root/'clip.wav';wavfile.write(audio,16000,(1000*np.sin(np.arange(16000)*.1)).astype(np.int16))
            output=predict(bundle,run,selection,audio)
            self.assertEqual(output['predictions']['arousal']['training_arm'],'noise_augmented')
            self.assertEqual(output['predictions']['valence']['training_arm'],'clean_only')
            self.assertEqual(output['predictions']['arousal']['status'],'research_output_only')
            self.assertAlmostEqual(sum(output['predictions']['arousal']['uncalibrated_score_distribution'].values()),1)
            selection.write_text('{}')
            with self.assertRaises(ValueError):predict(bundle,run,selection,audio)
            bundle.write_bytes(b'changed')
            with self.assertRaises(ValueError):predict(bundle,run,selection,audio)


if __name__=='__main__':unittest.main()
