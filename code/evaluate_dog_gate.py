"""Select the dog gate on development audio, then report descriptive held-out checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import math

from dog_audio_gate import DogAudioGate, DOG_INDICES, PARENT_INDICES, decide_scores

ROOT = Path(__file__).resolve().parents[1]
ESC_REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
CATEGORIES = ("cat", "cow", "pig", "sheep", "hen", "rooster", "chirping_birds",
              "crying_baby", "laughing", "engine")


def run(manifest, output, esc_dir, max_non_dog_acceptance=0., held_out_fold=4, policy_output=None, policy_id="dog-gate-v2"):
    output.mkdir(parents=True, exist_ok=True)
    esc_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://raw.githubusercontent.com/karoldvl/ESC-50/{ESC_REVISION}/"
    metadata = urllib.request.urlopen(base + "meta/esc50.csv", timeout=60).read()
    rows = list(csv.DictReader(io.StringIO(metadata.decode())))
    selected = []
    for fold in (2, held_out_fold):
        for category in CATEGORIES:
            selected.extend(sorted((r for r in rows if int(r["fold"]) == fold and r["category"] == category),
                                   key=lambda r: r["filename"])[:4])
    sources = [{r["src_file"] for r in selected if int(r["fold"]) == fold} for fold in (2, held_out_fold)]
    if sources[0] & sources[1]:
        raise ValueError("ESC source overlap between development and held-out checks")

    def download(row):
        path = esc_dir / row["filename"]
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(base + "audio/" + row["filename"], timeout=90).read())
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, selected))
    # Placeholder policy only bootstraps the verified model; no test data select it.
    temporary = output / "initial_policy.json"
    policy = {"model_id": "yamnet-audiomagic-f25b741", "policy_id": policy_id,
              "dog_threshold": .15, "dominance_ratio": 1., "other_threshold": .30}
    temporary.write_text(json.dumps(policy))
    gate = DogAudioGate(policy_path=temporary)
    split = json.loads((ROOT / "results/week3_baselines/split.json").read_text())
    records = json.loads(manifest.read_text())
    development = set(split["validation_ids"])
    dog_records = [r for r in records if r["audio_id"] in development or r["split"] == "test"]
    data = []

    def infer(path, audio_id, role, category, source):
        rate, raw = wavfile.read(path)
        if raw.dtype == np.uint8:
            audio = (raw.astype(np.float32) - 128) / 128
        elif np.issubdtype(raw.dtype, np.integer):
            audio = raw.astype(np.float32) / (2 ** (np.iinfo(raw.dtype).bits - 1))
        else:
            audio = raw.astype(np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if rate != 16000:
            divisor = math.gcd(rate, 16000)
            audio = resample_poly(audio, 16000 // divisor, rate // divisor)
        # Match the product's 15-second maximum; no affect labels are consulted.
        audio = audio[:15 * 16000]
        scores = gate.session.run(["output_0"], {"waveform": audio.astype(np.float32)})[0]
        peaks = scores.max(axis=0)
        rivals = [i for i in range(521) if i not in DOG_INDICES + PARENT_INDICES]
        other = max(rivals, key=lambda i: float(peaks[i]))
        return {"audio_id": audio_id, "role": role, "category": category, "source_id": source,
                "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                "seconds": len(audio) / 16000, "dog_score": float(peaks[list(DOG_INDICES)].max()),
                "other_score": float(peaks[other]), "other_index": other, "other_label": gate.labels[other]}

    # Development must be inferred, selected and saved before held-out inference.
    for role in ("development", "held_out"):
        for row in dog_records:
            if (row["audio_id"] in development) != (role == "development"):
                continue
            data.append(infer(row["path"], row["audio_id"], role, "dog", row["audio_id"]))
        for row in selected:
            if (int(row["fold"]) == 2) != (role == "development"):
                continue
            data.append(infer(esc_dir / row["filename"], row["filename"], role, row["category"], row["src_file"]))
        if role == "development":
            candidates = []
            for threshold in (.05, .10, .15, .20, .25, .30):
                for ratio in (.5, 1., 1.5, 2.):
                    accepted = lambda r: r["dog_score"] >= threshold and r["dog_score"] >= ratio * r["other_score"]
                    dogs = [r for r in data if r["category"] == "dog"]
                    others = [r for r in data if r["category"] != "dog"]
                    candidates.append({"dog_threshold": threshold, "dominance_ratio": ratio,
                                       "dog_acceptance": sum(map(accepted, dogs)) / len(dogs),
                                       "non_dog_acceptance": sum(map(accepted, others)) / len(others)})
            valid = [c for c in candidates if c["non_dog_acceptance"] <= max_non_dog_acceptance]
            if not valid:
                raise ValueError("No development policy qualifies; held-out inference was not run")
            best = max(valid, key=lambda c: (c["dog_acceptance"], -c["non_dog_acceptance"], c["dog_threshold"], c["dominance_ratio"]))
            policy.update({k: best[k] for k in ("dog_threshold", "dominance_ratio")})
            policy["selection"] = {"development_dogs": len(dogs), "development_non_dogs": len(others),
                                   "rule": f"max dog acceptance subject to empirical non-dog acceptance <= {max_non_dog_acceptance}",
                                   "selected_before_held_out_inference": True, "candidates": candidates}
            Path(policy_output or output / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
            print("Development policy frozen:", best, flush=True)

    for row in data:
        fake = np.zeros((1, 521), dtype=np.float32)
        fake[0, 69], fake[0, row["other_index"]] = row["dog_score"], row["other_score"]
        row["decision"] = decide_scores(fake, gate.labels, policy)["status"]
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    summary = []
    for role in ("development", "held_out"):
        for category in ("dog",) + CATEGORIES:
            group = [r for r in data if r["role"] == role and r["category"] == category]
            summary.append({"role": role, "category": category, "n": len(group),
                            **{status: sum(r["decision"] == status for r in group)
                               for status in ("dog_detected", "non_dog", "uncertain")}})
    run_record = {"model_id": policy["model_id"], "policy": policy, "esc_revision": ESC_REVISION,
                  "held_out_esc_fold": held_out_fold,
                  "esc_metadata_sha256": hashlib.sha256(metadata).hexdigest(),
                  "protocol_sha256": hashlib.sha256((ROOT / "research/dog_audio_gate_protocol.md").read_bytes()).hexdigest(),
                  "summary": summary, "limitations": "Descriptive check; AudioSet/ESC overlap not ruled out; clip-level development; no end-to-end affect accuracy claim."}
    (output / "run.json").write_text(json.dumps(run_record, indent=2) + "\n")
    temporary.unlink()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/dog_audio_gate")
    parser.add_argument("--esc-dir", type=Path, default=ROOT / "data/external/esc50-gate")
    parser.add_argument("--max-non-dog-acceptance", type=float, default=0.)
    parser.add_argument("--held-out-fold", type=int, choices=(1, 3, 4, 5), default=4)
    parser.add_argument("--policy-output", type=Path)
    parser.add_argument("--policy-id", default="dog-gate-v2")
    args = parser.parse_args()
    run(args.manifest, args.output, args.esc_dir, args.max_non_dog_acceptance,
        args.held_out_fold, args.policy_output, args.policy_id)
