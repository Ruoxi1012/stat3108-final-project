"""A separate audio-event gate; its scores are not calibrated species probabilities."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOG_INDICES = tuple(range(69, 76))
PARENT_INDICES = (67, 68, 81, 103)


def decide_scores(scores, labels, policy):
    """Match web_demo/dog-audio-gate.js; retain ambiguity rather than force a species."""
    values = np.asarray(scores)
    if (values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != 521
            or len(labels) != 521 or not np.isfinite(values).all()
            or np.any(values < -1e-6) or np.any(values > 1 + 1e-6)):
        raise ValueError("Invalid sound-detector scores")
    # ONNX sigmoid kernels can round zero to -5.96e-8. Permit only numerical
    # roundoff, not malformed output, and keep returned scores in [0, 1].
    values = np.clip(values, 0, 1)
    peaks = values.max(axis=0)
    dog = float(peaks[list(DOG_INDICES)].max())
    rivals = [i for i in range(521) if i not in DOG_INDICES + PARENT_INDICES]
    other_index = max(rivals, key=lambda i: float(peaks[i]))
    other = float(peaks[other_index])
    accepted = dog >= policy["dog_threshold"] and dog >= policy["dominance_ratio"] * other
    strong_other = other >= policy["other_threshold"] and other >= 2 * dog
    status = "dog_detected" if accepted else "non_dog" if strong_other else "uncertain"
    if status == "dog_detected":
        message = "Dog vocalization detected."
    elif status == "non_dog":
        if 76 <= other_index <= 80:
            message = "This sounds like a cat, not a dog. Dog affect analysis was skipped."
        elif other_index in (85, 86):
            message = "This sounds like a cow, not a dog. Dog affect analysis was skipped."
        else:
            message = "This does not appear to be a dog vocalization. Dog affect analysis was skipped."
    else:
        message = "We could not confidently identify a dog vocalization. Try a clearer clip of one dog."
    return {"status": status, "message": message, "detected_sound": str(labels[other_index]) if status != "dog_detected" else "Dog",
            "dog_score": dog, "other_score": other, "model_id": policy["model_id"],
            "policy_id": policy["policy_id"], "scores_calibrated": False}


class DogAudioGate:
    def __init__(self, model_dir=None, policy_path=None):
        import onnxruntime as ort
        directory = Path(model_dir or ROOT / "results/local/yamnet")
        spec = json.loads((ROOT / "web_demo/dog-gate-model.json").read_text())
        for name, digest in spec["files"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Sound-detector checksum mismatch: {name}")
        # Parse the verified CSV rather than trusting a generated labels.json.
        import csv
        with (directory / "yamnet_class_map.csv").open(newline="") as handle:
            self.labels = [row["display_name"] for row in csv.DictReader(handle)]
        self.policy = json.loads(Path(policy_path or ROOT / "web_demo/dog-gate-policy.json").read_text())
        if self.policy["model_id"] != spec["model_id"]:
            raise ValueError("Sound-detector policy/model mismatch")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(directory / "yamnet.onnx"), options, providers=["CPUExecutionProvider"])

    def __call__(self, samples):
        audio = np.asarray(samples, dtype=np.float32)
        # The WAV decoder validates scaling before resampling. Polyphase
        # resampling may slightly overshoot unity; match the browser's values.
        if (audio.ndim != 1 or not 1 <= len(audio) <= 15 * 16000
                or not np.isfinite(audio).all()):
            raise ValueError("Sound detector requires up to 15 seconds of mono 16 kHz audio")
        scores = self.session.run(["output_0"], {"waveform": audio})[0]
        return decide_scores(scores, self.labels, self.policy)


def gated_predict(samples, breed, detector, predictor):
    """A rejection must never call an affect classifier or return stale affect scores."""
    gate = detector(samples)
    if gate["status"] != "dog_detected":
        return {"status": gate["status"], "audio_check": gate, "predictions": {}}
    result = predictor(samples, breed)
    return {**result, "status": "analyzed", "audio_check": gate}
