"""Gate semantics, browser parity and independently recomputed recorded counts."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from dog_audio_gate import decide_scores, gated_predict


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = json.loads((ROOT / 'web_demo/dog-gate-policy.json').read_text())
        cls.labels = [f'class-{i}' for i in range(521)]

    def example(self, dog=.01, other=.9, index=78):
        scores = np.zeros((2, 521), dtype=np.float32)
        scores[0, 70], scores[1, index] = dog, other
        return scores

    def test_cats_cows_and_uncertainty_have_no_affect_predictions(self):
        for index, species in ((78, 'cat'), (86, 'cow')):
            decision = decide_scores(self.example(index=index), self.labels, self.policy)
            self.assertEqual(decision['status'], 'non_dog')
            self.assertIn(species, decision['message'])
            def unexpected(*args):
                self.fail('An unsupported recording reached the affect model')
            self.assertEqual(gated_predict([], 'husky', lambda _: decision, unexpected)['predictions'], {})
        uncertain = decide_scores(self.example(dog=.01, other=.02), self.labels, self.policy)
        self.assertEqual(uncertain['status'], 'uncertain')

    def test_dog_allows_inference_but_dominant_other_animal_does_not(self):
        yes = decide_scores(self.example(dog=.9, other=.1), self.labels, self.policy)
        self.assertEqual(yes['status'], 'dog_detected')
        calls = []
        result = gated_predict([1], 'shiba', lambda _: yes,
                               lambda audio, breed: calls.append(breed) or {'predictions': {'test': True}})
        self.assertEqual(calls, ['shiba'])
        self.assertEqual(result['status'], 'analyzed')
        self.assertNotEqual(decide_scores(self.example(dog=.6, other=.95), self.labels, self.policy)['status'], 'dog_detected')

    def test_invalid_scores_fail_closed(self):
        for scores in (np.zeros((0, 521)), np.zeros((2, 520)), np.full((1, 521), np.nan),
                       np.full((1, 521), 1.1), np.full((1, 521), -.1)):
            with self.subTest(shape=scores.shape), self.assertRaises(ValueError):
                decide_scores(scores, self.labels, self.policy)

    def test_onnx_sigmoid_roundoff_is_clamped(self):
        scores = np.full((2, 521), -5.9604645e-8, dtype=np.float32)
        scores[0, 78] = 1 + 1e-7
        decision = decide_scores(scores, self.labels, self.policy)
        self.assertEqual(decision['status'], 'non_dog')
        self.assertEqual(decision['dog_score'], 0)
        self.assertEqual(decision['other_score'], 1)

    def test_recorded_counts_and_development_only_selection(self):
        run = json.loads((ROOT / 'results/dog_audio_gate/run.json').read_text())
        with (ROOT / 'results/dog_audio_gate/predictions.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(self.policy['selection']['selected_before_held_out_inference'])
        dev = [r for r in rows if r['role'] == 'development']
        accepted = lambda r, c: float(r['dog_score']) >= c['dog_threshold'] and float(r['dog_score']) >= c['dominance_ratio'] * float(r['other_score'])
        for candidate in self.policy['selection']['candidates']:
            for category, key in (('dog', 'dog_acceptance'), ('other', 'non_dog_acceptance')):
                group = [r for r in dev if (r['category'] == 'dog') == (category == 'dog')]
                self.assertAlmostEqual(sum(accepted(r, candidate) for r in group) / len(group), candidate[key])
        for record in run['summary']:
            group = [r for r in rows if r['role'] == record['role'] and r['category'] == record['category']]
            self.assertEqual(len(group), record['n'])
            for status in ('dog_detected', 'non_dog', 'uncertain'):
                self.assertEqual(sum(r['decision'] == status for r in group), record[status])

    def test_python_and_browser_decisions_match(self):
        node = os.environ.get('NODE_BINARY') or shutil.which('node')
        if not node:
            self.skipTest('Node required for browser parity; run tests/test_dog_audio_gate.cjs separately')
        cases = [self.example(dog=d, other=o, index=i) for d, o, i in
                 [(0.9, .1, 78), (.01, .9, 78), (.01, .9, 86), (.01, .02, 0), (.6, .95, 78)]]
        payload = {'cases': [x.ravel().tolist() for x in cases], 'policy': self.policy, 'labels': self.labels}
        code = "require('./web_demo/dog-audio-gate.js');const x=JSON.parse(require('fs').readFileSync(0,'utf8'));console.log(JSON.stringify(x.cases.map(v=>DogAudioGate.decide(v,x.labels,x.policy))))"
        output = subprocess.check_output([node, '-e', code], cwd=ROOT, input=json.dumps(payload).encode())
        for scores, browser in zip(cases, json.loads(output)):
            self.assertEqual(decide_scores(scores, self.labels, self.policy), browser)


if __name__ == '__main__':
    unittest.main()
