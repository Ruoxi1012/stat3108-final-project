"""Exercise the real HTTP/WAV path with a fake model, never a pet recording."""
import copy
import io
import json
import sys
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from web_demo import DemoServer, decode_upload


def wav_bytes(rate=16000, channels=1, seconds=.1, silence=False):
    t = np.arange(int(rate * seconds)) / rate
    audio = np.zeros(len(t)) if silence else .2 * np.sin(2 * np.pi * 440 * t)
    if channels > 1:
        audio = np.repeat(audio[:, None], channels, axis=1)
    buffer = io.BytesIO()
    wavfile.write(buffer, rate, (audio * 32767).astype(np.int16))
    return buffer.getvalue()


class DecodeTests(unittest.TestCase):
    def test_stereo_is_resampled_to_mono_16khz(self):
        samples, duration, rate = decode_upload(wav_bytes(48000, 2))
        self.assertEqual(samples.shape, (1600,))
        self.assertEqual(rate, 48000)
        self.assertAlmostEqual(duration, .1)
        self.assertTrue(np.isfinite(samples).all())

    def test_invalid_silent_long_and_nonfinite_audio(self):
        nonfinite = io.BytesIO()
        wavfile.write(nonfinite, 16000, np.full(1600, np.nan, dtype=np.float32))
        for data in (b'not a WAV', wav_bytes(silence=True), wav_bytes(seconds=.01),
                     wav_bytes(seconds=15.01), wav_bytes(channels=3), nonfinite.getvalue()):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                decode_upload(data)


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calls = []
        cls.response = {'model_id': 'synthetic-test-only', 'predictions': {
            'arousal': {'prediction': 'Medium', 'score_distribution': {'Low': .2, 'Medium': .5, 'High': .3},
                        'status': 'research_output_only'},
            'valence': {'prediction': 'Negative', 'score_distribution': {'Negative': .5, 'Neutral': .3, 'Positive': .2},
                        'status': 'research_output_only'}}}

        def predictor(samples, breed):
            cls.calls.append((samples.shape, breed))
            if cls.failure:
                raise RuntimeError('private internal detail')
            return copy.deepcopy(cls.response)

        cls.failure = False
        cls.server = DemoServer(('127.0.0.1', 0), predictor,
                                lambda samples: {'status': 'dog_detected', 'message': 'Synthetic dog check'})
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, method, path, body=None, headers=None):
        connection = HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            result = connection.getresponse()
            return result.status, dict(result.getheaders()), result.read()
        finally:
            connection.close()

    def post(self, body=None, path='/api/predict?breed=husky', **headers):
        return self.request('POST', path, wav_bytes() if body is None else body,
                            {'Content-Type': 'audio/wav', **headers})

    def test_static_health_and_head(self):
        for path in ('/', '/app.js', '/styles.css', '/health'):
            with self.subTest(path=path):
                status, headers, body = self.request('GET', path)
                self.assertEqual(status, 200)
                self.assertTrue(body)
                self.assertEqual(headers['Cache-Control'], 'no-store')
                self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')
                self.assertIn("frame-ancestors 'none'", headers['Content-Security-Policy'])
        status, headers, body = self.request('HEAD', '/')
        self.assertEqual(status, 200)
        self.assertGreater(int(headers['Content-Length']), 0)
        self.assertEqual(body, b'')
        self.assertEqual(self.request('GET', '/missing')[0], 404)

    def test_successful_upload_has_recording_metadata_and_research_status(self):
        status, _, body = self.post(wav_bytes(48000, 2))
        self.assertEqual(status, 200)
        output = json.loads(body)
        self.assertEqual(output['recording'], {'seconds': .1, 'sample_rate': 48000})
        self.assertEqual(output['predictions']['arousal']['status'], 'research_output_only')
        self.assertEqual(self.calls[-1], ((1600,), 'husky'))

    def test_invalid_requests_do_not_reach_model(self):
        before = len(self.calls)
        cases = [(400, None, '/api/predict?breed=poodle', {}),
                 (400, None, '/api/predict?breed=husky&breed=shiba', {}),
                 (404, None, '/missing', {}),
                 (415, None, '/api/predict?breed=husky', {'Content-Type': 'text/plain'}),
                 (413, b'', '/api/predict?breed=husky', {}),
                 (413, None, '/api/predict?breed=husky', {'Content-Length': '9000000'}),
                 (422, b'invalid WAV', '/api/predict?breed=husky', {}),
                 (422, wav_bytes(silence=True), '/api/predict?breed=husky', {})]
        for expected, body, path, headers in cases:
            with self.subTest(expected=expected, path=path):
                status, _, response = self.post(body, path, **headers)
                self.assertEqual(status, expected)
                self.assertIn('error', json.loads(response))
        self.assertEqual(len(self.calls), before)

    def test_busy_model_and_failures_release_lock(self):
        self.server.inference_lock.acquire()
        try:
            self.assertEqual(self.post()[0], 503)
        finally:
            self.server.inference_lock.release()
        self.__class__.failure = True
        try:
            status, _, body = self.post()
            self.assertEqual(status, 500)
            self.assertNotIn('private internal detail', body.decode())
        finally:
            self.__class__.failure = False
        self.assertEqual(self.post()[0], 200)

    def test_nonfinite_model_response_returns_json_error_then_recovers(self):
        original = self.__class__.response
        self.__class__.response = {'bad_score': float('nan')}
        try:
            status, _, body = self.post()
            self.assertEqual(status, 500)
            self.assertIn('error', json.loads(body))
        finally:
            self.__class__.response = original
        self.assertEqual(self.post()[0], 200)

    def test_non_dog_and_uncertain_do_not_call_affect_model(self):
        original = self.server.dog_detector
        try:
            for decision in ('non_dog', 'uncertain'):
                with self.subTest(decision=decision):
                    before = len(self.calls)
                    self.server.dog_detector = lambda samples: {'status': decision, 'message': 'Try a dog recording'}
                    status, _, body = self.post()
                    result = json.loads(body)
                    self.assertEqual(status, 200)
                    self.assertEqual(result['audio_check']['status'], decision)
                    self.assertEqual(result['predictions'], {})
                    self.assertEqual(len(self.calls), before)
        finally:
            self.server.dog_detector = original

    def test_detector_failure_never_bypasses_check(self):
        original = self.server.dog_detector
        before = len(self.calls)
        def failure(samples):
            raise RuntimeError('detector unavailable')
        try:
            self.server.dog_detector = failure
            self.assertEqual(self.post()[0], 500)
            self.assertEqual(len(self.calls), before)
        finally:
            self.server.dog_detector = original
        self.assertEqual(self.post()[0], 200)


if __name__ == '__main__':
    unittest.main()
