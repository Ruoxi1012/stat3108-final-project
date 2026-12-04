"""Browser inference for the exported ExtraTrees classifier."""

import json

def initialize_valence():
    global roots, left, right, feature, threshold, probabilities
    with np.load("/valence.npz", allow_pickle=False) as exported:
        roots, left, right, feature, threshold, probabilities = (
            exported[name] for name in ("roots", "left", "right", "feature", "threshold", "probabilities")
        )


def decode_for_browser(breed):
    global audio, arousal_audio, duration
    if breed not in {"husky", "shiba"}:
        return "Choose Siberian Husky or Shiba Inu."
    try:
        with open("/clip.wav", "rb") as wav:
            audio, duration, _ = decode_upload(wav.read())
    except ValueError as error:
        return str(error)
    max_samples = 4 * SAMPLE_RATE
    start = max(0, (len(audio) - max_samples) // 2)
    arousal_audio = audio[start:start + max_samples].astype(np.float32)
    return ""


def predict_valence_json(breed):
    row = {"breed": breed}
    features = richer_features(mfcc_summary(audio)[None, :], fixed_log_mel(audio)[None, :, :], [row])[0]
    nodes = roots.copy()
    active = feature[nodes] >= 0
    while active.any():
        current = nodes[active]
        nodes[active] = np.where(
            features[feature[current]] <= threshold[current], left[current], right[current]
        )
        active = feature[nodes] >= 0
    scores = probabilities[nodes].mean(axis=0)
    return json.dumps({"seconds": round(duration, 2), "scores": scores.tolist()})
