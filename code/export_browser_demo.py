"""Export the frozen demonstration models to portable browser assets."""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

import baselines
from final_model import load_predictor
from improved_baselines import richer_features
from web_demo import MAX_SECONDS, MIN_SAMPLES, decode_upload


class BrowserArousal(torch.nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        scaler, svm = list(head.named_steps.values())
        # Compose standardization and the linear classifier.
        weight = svm.coef_ / scaler.scale_
        bias = svm.intercept_ - weight @ scaler.mean_
        self.register_buffer("weight", torch.from_numpy(weight.astype(np.float32)))
        self.register_buffer("bias", torch.from_numpy(bias.astype(np.float32)))

    def forward(self, waveform, breed):
        layers, _ = self.encoder.extract_features(waveform, num_layers=6)
        values = layers[-1]
        mean = values.mean(dim=1)
        std = ((values - mean.unsqueeze(1)).square().mean(dim=1)).sqrt()
        features = torch.cat((mean, std, breed), dim=1)
        return torch.softmax(features @ self.weight.T + self.bias, dim=1)


def export_trees(model, output):
    # Store each tree's child indices in a single shared index space.
    offsets = np.cumsum([0] + [tree.tree_.node_count for tree in model.estimators_])
    trees = [tree.tree_ for tree in model.estimators_]
    values = np.concatenate([tree.value[:, 0, :] for tree in trees])
    left = np.concatenate([tree.children_left + offset for tree, offset in zip(trees, offsets)])
    right = np.concatenate([tree.children_right + offset for tree, offset in zip(trees, offsets)])
    feature = np.concatenate([tree.feature for tree in trees])
    threshold = np.concatenate([tree.threshold for tree in trees])
    probabilities = values / values.sum(axis=1, keepdims=True)
    np.savez_compressed(output, roots=offsets[:-1], left=left, right=right,
                        feature=feature, threshold=threshold, probabilities=probabilities)


def export_acoustic_source(output):
    constants = ("SAMPLE_RATE", "FRAME_LENGTH", "HOP_LENGTH", "N_FFT", "MFCC_MELS",
                 "CNN_MELS", "CNN_FRAMES")
    functions = (baselines.hz_to_mel, baselines.mel_to_hz, baselines.mel_filterbank,
                 baselines.frame_power, baselines.log_mel, baselines.mfcc_summary,
                 baselines.fixed_log_mel, richer_features, decode_upload)
    header = ["import io", "import math", "import numpy as np", "from scipy.fft import dct",
              "from scipy.io import wavfile", "from scipy.signal import resample_poly",
              f"MAX_SECONDS = {MAX_SECONDS}", f"MIN_SAMPLES = {MIN_SAMPLES}"]
    header += [f"{name} = {getattr(baselines, name)}" for name in constants]
    output.write_text("\n".join(header) + "\n\n" + "\n".join(map(inspect.getsource, functions)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    directory = Path("results/local/models/aves")
    parser.add_argument("--bundle", type=Path, default=Path("results/local/final_model.joblib"))
    parser.add_argument("--model", type=Path, default=directory / "aves-base-bio.torchaudio.pt")
    parser.add_argument("--config", type=Path, default=directory / "aves-base-bio.torchaudio.model_config.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    bundle, encoder = load_predictor(args.bundle, args.model, args.config)
    arousal = BrowserArousal(encoder, bundle["targets"]["arousal"]["model"]).eval()
    torch.onnx.export(
        arousal, (torch.zeros(1, 16000), torch.tensor([[1.0, 0.0]])),
        args.output / "arousal.onnx", opset_version=17,
        input_names=["waveform", "breed"], output_names=["scores"],
        dynamic_axes={"waveform": {1: "samples"}},
    )
    export_trees(bundle["targets"]["valence"]["model"], args.output / "valence.npz")
    export_acoustic_source(args.output / "acoustic.py")
    labels = {name: record["labels"] for name, record in bundle["targets"].items()}
    (args.output / "model.json").write_text(json.dumps(labels) + "\n")


if __name__ == "__main__":
    main()
