"""Train per-candidate filters and measure retained Transkun + DTW errors."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.maestro_e_verifier_eval import evaluate, fit_scalar, predict_scalar, select_thresholds


SEED = 53
MODES = ("metadata", "metadata_audio", "metadata_score", "joint")
RESULTS = Path("experiments/results/maestro_e_verifier")
OUTPUTS = Path("experiments/outputs")


def patch_encoder():
    return nn.Sequential(
        nn.Conv2d(1, 8, 5, stride=2, padding=2), nn.SiLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.SiLU(),
        nn.AvgPool2d(3, stride=2), nn.Flatten(), nn.Linear(108, 20), nn.SiLU(),
    )


class CandidateVerifier(nn.Module):
    def __init__(self, meta_dim, mode):
        super().__init__()
        self.acoustic = patch_encoder() if mode in ("joint", "metadata_audio") else None
        self.symbolic = patch_encoder() if mode in ("joint", "metadata_score") else None
        self.register_buffer("mean", torch.zeros(meta_dim))
        self.register_buffer("scale", torch.ones(meta_dim))
        self.context = nn.Sequential(nn.Linear(meta_dim + 1, 20), nn.SiLU())
        # With both inputs, the head also sees their elementwise interaction.
        channels = 20 * (1 + int(self.acoustic is not None) + int(self.symbolic is not None) + int(mode == "joint"))
        self.head = nn.Sequential(nn.Linear(channels, 32), nn.SiLU(), nn.Dropout(0.15), nn.Linear(32, 2))

    def forward(self, audio, score, meta, kind):
        context = torch.cat(((meta - self.mean) / self.scale, kind[:, None].float()), dim=1)
        features = [self.context(context)]
        if self.acoustic is not None:
            sound = self.acoustic(audio.unsqueeze(1))
            features.append(sound)
        if self.symbolic is not None:
            symbols = self.symbolic(score.unsqueeze(1))
            features.append(symbols)
        if self.acoustic is not None and self.symbolic is not None:
            features.append(sound * symbols)
        return self.head(torch.cat(features, dim=1)).gather(1, kind[:, None]).squeeze(1)


def load_songs(rows, split, root):
    songs = {}
    for row in rows:
        if row["split"] != split:
            continue
        sid = row["sample_id"]
        with np.load(root / f"{sid}.npz", allow_pickle=False) as sample:
            if sample["sample_id"].item() != sid:
                raise ValueError(f"Feature identity mismatch for {sid}")
            songs[sid] = {k: sample[k] for k in sample.files}
    return songs


def tensors(songs):
    names = ("audio", "score", "meta", "kind", "target")
    data = [np.concatenate([song[key] for song in songs.values()]) for key in names]
    return tuple(torch.as_tensor(array, dtype=(torch.long if key == "kind" else torch.float32))
                 for array, key in zip(data, names))


def logits(model, arrays, indices):
    return model(*(array[indices].to("cuda") for array in arrays[:4]))


@torch.inference_mode()
def predict(model, songs):
    model.eval()
    scores = {}
    for sid, song in songs.items():
        arrays = [torch.as_tensor(song[key], dtype=(torch.long if key == "kind" else torch.float32))
                  for key in ("audio", "score", "meta", "kind")]
        chunks = [logits(model, arrays, slice(i, i + 512)).sigmoid().cpu().numpy()
                  for i in range(0, len(song["kind"]), 512)]
        scores[sid] = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
    return scores


def validation_loss(songs, scores):
    # Equal weight per error type, independent of the validation candidate mix.
    probs = np.concatenate(list(scores.values())).astype(np.float64).clip(1e-7, 1 - 1e-7)
    y = np.concatenate([songs[k]["target"] for k in scores])
    kinds = np.concatenate([songs[k]["kind"] for k in scores])
    losses = -(y * np.log(probs) + (1 - y.astype(np.float64)) * np.log1p(-probs))
    return float(np.mean([losses[kinds == k].mean() for k in (0, 1)]))


def context_check(model, validation, thresholds):
    """On validation only, swap one modality between same-pitch, same-type candidates."""
    original = predict(model, validation)
    report = {}
    for modality in ("audio", "score"):
        changed = {}
        swapped = 0
        for sid, song in validation.items():
            order = np.arange(len(song["kind"]))
            for kind, pitch in np.unique(np.column_stack((song["kind"], song["pitch"])), axis=0):
                group = np.flatnonzero((song["kind"] == kind) & (song["pitch"] == pitch))
                if len(group) > 1:
                    order[group] = np.roll(group, 1)
            swapped += int(np.count_nonzero(order != np.arange(len(order))))
            changed[sid] = {**song, modality: song[modality][order]}
        scores = predict(model, changed)
        thresholds_by_kind = np.array([thresholds["missing"], thresholds["extra"]])
        flips = 0
        score_difference = 0.0
        for sid, song in validation.items():
            cutoff = thresholds_by_kind[song["kind"]]
            flips += int(np.count_nonzero((scores[sid] >= cutoff) != (original[sid] >= cutoff)))
            score_difference += float(np.abs(scores[sid] - original[sid]).sum())
        report[modality] = {"candidates_swapped": swapped, "decisions_changed": flips,
                            "mean_abs_score_change_swapped": score_difference / swapped if swapped else None,
                            "classes": evaluate(validation, scores, thresholds)["classes"]}
    return report


def fit_network(train, val, mode, epochs, checkpoints):
    torch.manual_seed(SEED)
    features = tensors(train)
    _, _, meta, kind, target = features
    counts = torch.bincount(kind, minlength=2)
    if not torch.all(counts > 0):
        raise ValueError("Both error types need training candidates.")
    model = CandidateVerifier(meta.shape[1], mode).to("cuda")
    model.mean.copy_(meta.mean(dim=0))
    model.scale.copy_(meta.std(dim=0, unbiased=False).clamp_min(0.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    kind_weights = (len(kind) / (2 * counts)).to("cuda")
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(kind)).split(192):
            predictions = logits(model, features, idx)
            terms = F.binary_cross_entropy_with_logits(predictions, target[idx].to("cuda"), reduction="none")
            loss = (terms * kind_weights[kind[idx].to("cuda")]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()
        score = validation_loss(val, predict(model, val))
        if score < best_loss:
            best_loss, best_epoch = score, epoch
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    if best_state is None:
        raise ValueError("No finite validation loss")
    model.load_state_dict(best_state)
    val_probs = predict(model, val)
    thresholds = select_thresholds(val, val_probs)
    names = next(iter(train.values()))["meta_names"].tolist()
    checkpoint = {"state_dict": best_state, "mode": mode, "meta_names": names, "thresholds": thresholds,
                  "epoch": best_epoch, "seed": SEED}
    path = checkpoints / f"{mode}.pt"
    temp = path.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    os.replace(temp, path)
    return {"thresholds": thresholds, "epoch": best_epoch, "validation_loss": best_loss,
            "validation": evaluate(val, val_probs, thresholds)}, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=RESULTS / "manifest.csv")
    parser.add_argument("--features", type=Path, default=OUTPUTS / "maestro_e_verifier_features")
    parser.add_argument("--checkpoints", type=Path, default=OUTPUTS / "maestro_e_verifiers")
    parser.add_argument("--out", type=Path, default=RESULTS / "metrics.json")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1 or not torch.cuda.is_available():
        parser.error("A CUDA device and at least one epoch are required.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with args.manifest.open(newline="", encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    if len({r["sample_id"] for r in rows}) != len(rows) or len({(r["composer"], r["title"]) for r in rows}) != len(rows):
        parser.error("Each sampled recording and composition must be unique.")
    train = load_songs(rows, "train", args.features)
    val = load_songs(rows, "validation", args.features)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    models = {}
    pass_all = {"missing": 0.0, "extra": 0.0}
    val_all = {sid: np.ones(len(song["kind"])) for sid, song in val.items()}
    results = {"dtw": {"thresholds": pass_all, "validation": evaluate(val, val_all, pass_all)}}
    scalar = fit_scalar(train)
    scalar_val = predict_scalar(scalar, val)
    thresholds = select_thresholds(val, scalar_val)
    results["logistic"] = {"thresholds": thresholds, "validation": evaluate(val, scalar_val, thresholds)}
    for mode in MODES:
        results[mode], models[mode] = fit_network(train, val, mode, args.epochs, args.checkpoints)
        print(f"{mode}: selected epoch {results[mode]['epoch']}, thresholds {results[mode]['thresholds']}", flush=True)
    sensitivity = context_check(models["joint"], val, results["joint"]["thresholds"])
    # Test labels are first opened after every network, threshold and baseline is frozen.
    test = load_songs(rows, "test", args.features)
    test_all = {sid: np.ones(len(song["kind"])) for sid, song in test.items()}
    outcomes = {"dtw": test_all, "logistic": predict_scalar(scalar, test)}
    outcomes.update({mode: predict(model, test) for mode, model in models.items()})
    for mode, values in outcomes.items():
        results[mode]["test"] = evaluate(test, values, results[mode]["thresholds"])
    report = {"manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "torch": torch.__version__, "device": torch.cuda.get_device_name(), "epochs": args.epochs,
              "seed": SEED, "models": results, "validation_context_check": sensitivity}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, args.out)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
