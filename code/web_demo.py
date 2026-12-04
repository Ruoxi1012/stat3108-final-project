"""Serve a browser interface to the frozen two-head canine-affect model."""

import argparse
import io
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore, Lock
from urllib.parse import parse_qs, urlsplit

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16000
ASSETS = ROOT / "web_demo"
MAX_BYTES = 8 * 1024 * 1024
MAX_SECONDS = 15
MIN_SAMPLES = 400
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


def decode_upload(data):
    """Validate and convert one in-memory WAV to 16 kHz mono."""
    if data[:4] not in (b"RIFF", b"RIFX") or data[8:12] != b"WAVE":
        raise ValueError("Choose a valid WAV recording.")
    try:
        rate, raw = wavfile.read(io.BytesIO(data))
    except (ValueError, EOFError, OSError) as error:
        raise ValueError("This WAV could not be decoded. Export it as uncompressed WAV.") from error
    if not 8000 <= rate <= 96000 or raw.ndim not in (1, 2):
        raise ValueError("Use a WAV with a sample rate between 8 and 96 kHz.")
    if raw.ndim == 2 and raw.shape[1] not in (1, 2):
        raise ValueError("Use a mono or stereo WAV.")
    duration = raw.shape[0] / rate
    if not MIN_SAMPLES / SAMPLE_RATE <= duration <= MAX_SECONDS:
        raise ValueError(f"Choose a recording between 0.025 and {MAX_SECONDS} seconds long.")

    if raw.dtype == np.uint8:
        samples = (raw.astype(np.float64) - 128) / 128
    elif np.issubdtype(raw.dtype, np.signedinteger):
        samples = raw.astype(np.float64) / (2 ** (np.iinfo(raw.dtype).bits - 1))
    elif np.issubdtype(raw.dtype, np.floating):
        samples = raw.astype(np.float64)
    else:
        raise ValueError("Export the recording as uncompressed WAV.")
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1:
        raise ValueError("The WAV contains invalid audio samples.")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(SAMPLE_RATE, rate)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor)
    if np.max(np.abs(samples - samples.mean())) <= 1e-7:
        raise ValueError("This clip is silent. Choose a recording with an audible bark.")
    return samples, duration, rate


class DemoServer(ThreadingHTTPServer):
    def __init__(self, address, predictor, dog_detector):
        self.predictor = predictor
        self.dog_detector = dog_detector
        self.inference_lock = Lock()
        self.request_slots = BoundedSemaphore(12)
        super().__init__(address, DemoHandler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        return connection, address

    def process_request(self, request, client_address):
        if self.request_slots.acquire(blocking=False):
            try:
                super().process_request(request, client_address)
            except Exception:
                self.request_slots.release()
                raise
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.request_slots.release()


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Avoid keeping a log of visitor addresses or requests.
        pass

    def respond(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; media-src blob:; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def json_response(self, status, record):
        payload = json.dumps(record, allow_nan=False).encode()
        self.respond(status, "application/json; charset=utf-8", payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            self.json_response(200, {"status": "ready"})
        elif path in STATIC:
            name, content_type = STATIC[path]
            self.respond(200, content_type, (ASSETS / name).read_bytes())
        else:
            self.json_response(404, {"error": "Page not found."})

    do_HEAD = do_GET

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/predict":
            self.json_response(404, {"error": "Page not found."})
            return
        breed, *extra = parse_qs(url.query).get("breed", [""])
        if breed not in {"husky", "shiba"} or extra:
            self.json_response(400, {"error": "Choose Siberian Husky or Shiba Inu."})
            return
        if self.headers.get_content_type() != "audio/wav":
            self.json_response(415, {"error": "Upload the recording as a WAV file."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BYTES:
            self.json_response(413, {"error": "Choose a non-empty WAV under 8 MB."})
            return
        if not self.server.inference_lock.acquire(blocking=False):
            self.json_response(503, {"error": "Someone else is analyzing a clip. Try again in a moment."})
            return
        try:
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("The upload was interrupted. Try sending it again.")
            samples, duration, rate = decode_upload(data)
            from dog_audio_gate import gated_predict
            result = gated_predict(samples, breed, self.server.dog_detector, self.server.predictor)
            result["recording"] = {"seconds": round(duration, 2), "sample_rate": rate}
        except TimeoutError:
            self.json_response(408, {"error": "The upload timed out. Try sending it again."})
        except ValueError as error:
            self.json_response(422, {"error": str(error)})
        except Exception:
            self.json_response(500, {"error": "The model could not process this clip."})
        else:
            # An invalid model response should be a recoverable JSON error,
            # not a dropped connection (e.g. non-finite research scores).
            try:
                payload = json.dumps(result, allow_nan=False).encode()
            except (TypeError, ValueError):
                self.json_response(500, {"error": "The model returned invalid scores. Try another clip."})
            else:
                self.respond(200, "application/json; charset=utf-8", payload)
        finally:
            self.server.inference_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bundle", type=Path, default=ROOT / "results/local/final_model.joblib")
    model_dir = ROOT / "results/local/models/aves"
    parser.add_argument("--model", type=Path, default=model_dir / "aves-base-bio.torchaudio.pt")
    parser.add_argument("--config", type=Path, default=model_dir / "aves-base-bio.torchaudio.model_config.json")
    parser.add_argument("--dog-gate-dir", type=Path, default=ROOT / "results/local/yamnet")
    args = parser.parse_args()
    # Keep WAV validation, HTTP tests, and --help usable without loading the
    # full ML stack or any model weights.
    import torch
    from dog_audio_gate import DogAudioGate
    from final_model import load_predictor, predict_audio
    print("Loading the frozen AVES-bio and acoustic models…", flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    detector = DogAudioGate(args.dog_gate_dir)
    bundle, encoder = load_predictor(args.bundle, args.model, args.config)

    def predictor(samples, breed):
        return predict_audio(samples, breed, bundle, encoder)

    with DemoServer(("127.0.0.1", args.port), predictor, detector) as server:
        print(f"Bark Beyond Identity is ready at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
