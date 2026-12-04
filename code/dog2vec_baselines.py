"""Frozen Dog2vec comparison; select only on the existing development split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from baselines import (load_manifest, fixed_split, read_audio, encode_labels,
                       classical_model, sha256)
from pretrained_baselines import fixed_audio, make_head, evaluate

LAYERS = (3, 6, 9, 12)
C_GRID = (0.0001, 0.001, 0.01, 0.1)
EXPECTED_MD5 = "ca1c5a73388858e57b7a0c4ce691d315"

def extract(rows, checkpoint, cache, device):
    import fairseq
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5()
    with open(checkpoint, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != EXPECTED_MD5:
        raise ValueError("Checkpoint is not the declared official Dog2vec file")
    metadata = {"checkpoint_md5": digest.hexdigest(), "layers": list(LAYERS),
                "audio_ids": [r["audio_id"] for r in rows],
                "audio_sha256": [sha256(r["path"]) for r in rows],
                "pooling": "mean and population std", "max_seconds": 4}
    meta = cache / "metadata.json"
    if meta.exists() and json.loads(meta.read_text()) != metadata:
        raise ValueError("Cache mismatch; choose a fresh cache")
    meta.write_text(json.dumps(metadata, indent=2))
    model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([checkpoint])
    model = model[0].eval().to(device)
    vectors = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            dest = cache / f"{i:05d}.npy"
            if dest.exists():
                pooled = np.load(dest, allow_pickle=False)
            else:
                x = torch.from_numpy(fixed_audio(read_audio(row["path"]))).to(device)
                if task.cfg.normalize:
                    x = F.layer_norm(x, x.shape)
                x = x.view(1, -1)
                parts = []
                for layer in LAYERS:
                    feat, _ = model.extract_features(source=x, padding_mask=None,
                                                     mask=False, output_layer=layer)
                    feat = feat.squeeze(0)
                    parts.append(torch.cat([feat.mean(0), feat.std(0, unbiased=False)]))
                pooled = torch.stack(parts).cpu().numpy().astype(np.float32)
                if not np.isfinite(pooled).all():
                    raise ValueError(f"Invalid embedding: {row['audio_id']}")
                temp = dest.with_suffix(".tmp.npy")
                np.save(temp, pooled)
                temp.replace(dest)
            if pooled.ndim != 2 or pooled.shape[0] != len(LAYERS) or not np.isfinite(pooled).all():
                raise ValueError(f"Invalid cached embedding: {dest}")
            vectors.append(pooled)
            if (i+1) % 25 == 0:
                print(f"Dog2vec: {i+1}/{len(rows)}", flush=True)
    return np.stack(vectors)

def features(embeddings, rows, layer, pooling, breed):
    x = embeddings[:, LAYERS.index(layer)]
    if pooling == "mean":
        x = x[:, :x.shape[1]//2]
    if breed:
        x = np.column_stack((x, [r["breed"] == "husky" for r in rows],
                             [r["breed"] == "shiba" for r in rows]))
    return x

def run(args):
    out = Path(args.output)
    if out.exists():
        raise ValueError("Choose a new output directory")
    train, test = load_manifest(args.manifest)
    test = sorted(test, key=lambda r: r["audio_id"])
    rows = train + test
    embeddings = extract(rows, args.checkpoint, args.cache, args.device)
    idx = {r["audio_id"]: i for i, r in enumerate(rows)}
    fit, val = fixed_split(train)
    fit = np.array([idx[k] for k in fit])
    val = np.array([idx[k] for k in val])
    n = len(train)
    baseline = np.load(args.week3_cache, allow_pickle=False)
    bi = {k: i for i, k in enumerate(baseline["audio_ids"])}
    bx = baseline["mfcc"][[bi[r["audio_id"]] for r in rows]]
    results, selections, predictions = [], {}, []
    for target in ("arousal", "valence"):
        y = encode_labels(rows, target)
        trials = []
        for layer in LAYERS:
            for pooling in ("mean", "mean_std"):
                for breed in (False, True):
                    x = features(embeddings, rows, layer, pooling, breed)
                    for c in C_GRID:
                        pred = make_head(c).fit(x[fit], y[fit]).predict(x[val])
                        score = float(f1_score(y[val], pred, average="macro"))
                        trials.append(dict(layer=layer, pooling=pooling, breed=breed,
                                           C=c, validation_macro_f1=score))
        best = max(trials, key=lambda t: (t["validation_macro_f1"],
                   t["pooling"] == "mean", not t["breed"], -t["C"], -t["layer"]))
        selections[target] = {"selected": best, "trials": trials}
        x = features(embeddings, rows, best["layer"], best["pooling"], best["breed"])
        pred = make_head(best["C"]).fit(x[:n], y[:n]).predict(x[n:])
        bp = classical_model("MFCC linear SVM", 0.01).fit(bx[:n], y[:n]).predict(bx[n:])
        results.append(evaluate(target, rows, test, y[n:], pred, bp))
        for row, label, p, b in zip(test, y[n:], pred, bp):
            predictions.append(dict(audio_id=row["audio_id"], breed=row["breed"],
                                    target=target, label=int(label), prediction=int(p),
                                    baseline_prediction=int(b)))
    out.mkdir(parents=True)
    (out/"run.json").write_text(json.dumps(dict(manifest_sha256=sha256(args.manifest),
        checkpoint_md5=EXPECTED_MD5, selection=selections, results=results,
        status="exploratory; official test previously inspected"), indent=2, allow_nan=False))
    with (out/"predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(predictions[0]))
        w.writeheader()
        w.writerows(predictions)
    with (out/"summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target","validation_macro_f1","official_macro_f1","baseline_macro_f1",
                    "difference","difference_ci_low","difference_ci_high"])
        for r in results:
            w.writerow([r["target"],selections[r["target"]]["selected"]["validation_macro_f1"],
                        r["macro_f1"],r["week3_macro_f1"],r["macro_f1_difference"],
                        *r["difference_95_ci"]])
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", default="results/local/dog2vec")
    p.add_argument("--week3-cache", default="results/local/week3_features.npz")
    p.add_argument("--output", default="results/dog2vec_v1")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
