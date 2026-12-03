import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from retrieve_data import audio_spec, verified_write


class RetrievalTests(unittest.TestCase):
    def test_lfs_pointer_spec_and_path_validation(self):
        pointer = b'version https://git-lfs.github.com/spec/v1\noid sha256:' + b'a'*64 + b'\nsize 1234\n'
        self.assertEqual(audio_spec('husky/train/husky_train_00000.wav', pointer), ('a'*64, 1234, None))
        for name in ('../escape.wav', 'husky/train/shiba_test_00000.wav'):
            with self.assertRaises(ValueError):
                audio_spec(name, pointer)
        with self.assertRaises(ValueError):
            audio_spec('husky/train/husky_train_00000.wav', b'not audio')

    def test_checksum_failure_does_not_replace_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'audio.wav'
            path.write_bytes(b'existing')
            with self.assertRaises(ValueError):
                verified_write(path, b'corrupt', 'a'*64)
            self.assertEqual(path.read_bytes(), b'existing')
            verified_write(path, b'verified', hashlib.sha256(b'verified').hexdigest())
            self.assertEqual(path.read_bytes(), b'verified')
            self.assertFalse(path.with_name(path.name+'.partial').exists())


if __name__ == '__main__':
    unittest.main()
