import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from demo_check import REQUIRED_SOURCE, check


class DemoCheckTests(unittest.TestCase):
    def fixture(self, root):
        for relative in REQUIRED_SOURCE:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('synthetic test fixture')
        model = root / 'model.pt'
        config = root / 'model.json'
        bundle = root / 'bundle.joblib'
        model.write_bytes(b'synthetic weights, never deserialized')
        config.write_text('{}')
        bundle.write_bytes(b'synthetic bundle, never deserialized')
        (root / 'requirements.txt').write_text('numpy==1.26.4\n')
        (root / 'requirements-gate.txt').write_text('numpy==1.26.4\n')
        gate = root / 'results/local/yamnet'
        gate.mkdir(parents=True)
        (gate / 'yamnet.onnx').write_bytes(b'synthetic gate weights')
        (root / 'web_demo/dog-gate-model.json').write_text(json.dumps({'model_id': 'test', 'files': {
            'yamnet.onnx': hashlib.sha256((gate / 'yamnet.onnx').read_bytes()).hexdigest()}}))
        (root / 'web_demo/dog-gate-policy.json').write_text(json.dumps({'model_id': 'test'}))
        (root / 'results/week6_aves_bio/run.json').write_text(json.dumps({
            'model_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
            'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest()}))
        return {'root': root, 'model': model, 'config': config, 'bundle': bundle}

    def test_source_profile_needs_no_local_model_or_dependency_import(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            with patch('demo_check.metadata.version', side_effect=AssertionError('not needed')):
                self.assertTrue(check(paths['root'], 'source')['ok'])
            (paths['root'] / 'web_demo/app.js').unlink()
            self.assertFalse(check(paths['root'], 'source')['ok'])

    def test_demo_verifies_encoder_hash_and_dependency_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            with patch('demo_check.metadata.version', return_value='1.26.4'):
                self.assertTrue(check(**paths)['ok'])
                paths['model'].write_bytes(b'changed weights')
                report = check(**paths)
                self.assertFalse(report['ok'])
                self.assertTrue(any('SHA-256' in item['detail'] for item in report['checks']))
            with patch('demo_check.metadata.version', return_value='2.0.2'):
                self.assertFalse(check(**paths)['ok'])
            with patch('demo_check.metadata.version', side_effect=metadata.PackageNotFoundError('numpy')):
                self.assertFalse(check(**paths)['ok'])

    def test_missing_artifact_and_lfs_pointer_are_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            paths['bundle'].write_text('version https://git-lfs.github.com/spec/v1\n')
            paths['config'].unlink()
            with patch('demo_check.metadata.version', return_value='1.26.4'):
                report = check(**paths)
            failures = [item for item in report['checks'] if not item['ok']]
            self.assertEqual(len(failures), 2)
            self.assertTrue(any('Git LFS pointer' in item['detail'] for item in failures))


if __name__ == '__main__':
    unittest.main()
