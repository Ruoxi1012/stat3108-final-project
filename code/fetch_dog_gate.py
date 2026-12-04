"""Retrieve checksum-pinned YAMNet assets without uploading any user audio."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "web_demo/dog-gate-model.json"


def fetch(output, spec_path=SPEC):
    spec = json.loads(Path(spec_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/"
    for name, expected in spec["files"].items():
        destination = output / name
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
            continue
        with urllib.request.urlopen(base + name, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}; no model loaded")
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(destination)
    rows = list(csv.DictReader(io.StringIO((output / "yamnet_class_map.csv").read_text())))
    if [int(row["index"]) for row in rows] != list(range(spec["classes"])):
        raise ValueError("Unexpected YAMNet class order")
    labels = [row["display_name"] for row in rows]
    (output / "labels.json").write_text(json.dumps(labels) + "\n")
    # Keep the model identity and license alongside deployment artifacts.
    (output / "model.json").write_text(json.dumps(spec, indent=2) + "\n")
    (output / "NOTICE.txt").write_text(
        "YAMNet: Google LLC, Apache-2.0; see LICENSE.\n"
        "ONNX format conversion: Audio Magic (weights unchanged).\n"
        f"Source: {base}\n"
        "AudioSet ontology/class labels: Google, CC BY 4.0.\n"
        "https://research.google.com/audioset/ontology/index.html\n"
        "https://creativecommons.org/licenses/by/4.0/\n"
    )
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/local/yamnet")
    args = parser.parse_args()
    print(json.dumps(fetch(args.output), indent=2))
