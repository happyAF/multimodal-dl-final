"""Fit small GPU onset detectors to the fixed MAESTRO-E pilot and compare inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
import torch
from torch import nn
from torch.nn import functional as F

from experiments.maestro_e_baseline import matched_onsets


KINDS = ("missing", "extra")
MODES = ("audio", "score", "aligned_score", "joint")
CHUNK = 128
BATCH = 12
SEED = 41
HOP = 0.02


class ErrorDetector(nn.Module):
    """Use local pitch and time context from separate sound and score encoders."""

    def __init__(self):
        super().__init__()
        self.acoustic = nn.Sequential(nn.Conv2d(2, 12, (7, 3), padding=(3, 1)), nn.SiLU())
        self.symbolic = nn.Sequential(nn.Conv2d(1, 12, (9, 3), padding=(4, 1)), nn.SiLU())
        self.compare = nn.Sequential(
            nn.Conv2d(36, 20, (5, 3), padding=(2, 1)), nn.SiLU(),
            nn.Conv2d(20, 16, (5, 3), dilation=(2, 1), padding=(4, 1)), nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )

    def forward(self, inputs):
        spectrum = inputs[:, :1]
        flux = F.pad(torch.diff(spectrum, dim=2), (0, 0, 1, 0)).clamp_min(0)
        sound = self.acoustic(torch.cat((spectrum, flux), dim=1))
        score = self.symbolic(inputs[:, 1:2])
        return self.compare(torch.cat((sound, score, sound * score), dim=1))


def load_split(rows, split, features, mode):
    songs = {}
    for row in rows:
        if row["split"] != split:
            continue
        song_id = row["sample_id"]
        with np.load(features / f"{song_id}.npz", allow_pickle=False) as data:
            if not np.isclose(float(data["hop_seconds"]), HOP):
                raise ValueError("Feature hop differs from the detector's 20 ms time grid.")
            audio = data["audio"]
            score = data["nominal_score" if mode == "score" else "score"]
            if mode in ("score", "aligned_score"):
                audio = np.zeros_like(audio)
            if mode == "audio":
                score = np.zeros_like(score)
            inputs = torch.from_numpy(np.stack((audio, score)).astype(np.float32))
            labels = torch.from_numpy(data["targets"].astype(np.float32))
            events = [data[f"{kind}_events"].tolist() for kind in KINDS]
            songs[song_id] = (inputs, labels, events)
    if not songs:
        raise ValueError(f"No songs in split {split!r}")
    return songs


def fit(model, songs, epochs, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    tiles = []
    for inputs, labels, _ in songs.values():
        for start in range(0, inputs.shape[1], CHUNK):
            x = inputs[:, start:start + CHUNK]
            y = labels[:, start:start + CHUNK]
            frames = x.shape[1]
            pad = (0, 0, 0, CHUNK - frames)
            tiles.append((F.pad(x, pad), F.pad(y, pad), frames))
    inputs, labels, lengths = zip(*tiles)
    inputs = torch.stack(inputs).to(device)
    labels = torch.stack(labels).to(device)
    valid = torch.arange(CHUNK, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
    valid = valid[:, None, :, None]
    # Reward a short onset neighbourhood during training. Evaluation uses the raw event times.
    targets = F.max_pool2d(labels, (3, 1), stride=1, padding=(1, 0))
    cells = valid.sum() * labels.shape[-1]
    positives = (targets * valid).sum(dim=(0, 2, 3)).clamp_min(1)
    weights = (0.2 * (cells - positives) / positives).clamp(1, 800).view(1, 2, 1, 1)
    for _ in range(epochs):
        for indices in torch.randperm(len(tiles), device=device).split(BATCH):
            logits = model(inputs[indices])
            loss = F.binary_cross_entropy_with_logits(logits, targets[indices], pos_weight=weights,
                                                       reduction="none")
            loss = (loss * valid[indices]).sum() / (valid[indices].sum() * 2 * labels.shape[-1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def peak_candidates(model, songs, device):
    model.eval()
    result = {}
    for song_id, (inputs, _, _) in songs.items():
        probs = model(inputs.unsqueeze(0).to(device)).sigmoid().squeeze(0).cpu().numpy()
        by_class = []
        for roll in probs:
            peaks = []
            for column in range(roll.shape[1]):
                curve = np.pad(roll[:, column], (1, 1), constant_values=-1.0)
                frames = find_peaks(curve, distance=4)[0] - 1
                peaks.extend((float(roll[t, column]), column + 21, t * HOP) for t in frames)
            by_class.append(peaks)
        result[song_id] = by_class
    return result


def class_metrics(songs, candidates, kind, threshold):
    tp = predicted = labelled = 0
    for song_id, (_, _, events) in songs.items():
        selected = [(pitch, t) for prob, pitch, t in candidates[song_id][kind] if prob >= threshold]
        truth = events[kind]
        tp += matched_onsets(selected, truth, 0.05)
        predicted += len(selected)
        labelled += len(truth)
    return {"tp": tp, "fp": predicted - tp, "fn": labelled - tp,
            "f1": 2 * tp / (predicted + labelled) if predicted + labelled else None}


def experiment(rows, features, mode, epochs, checkpoint_dir):
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    model = ErrorDetector().to(device)
    train = load_split(rows, "train", features, mode)
    fit(model, train, epochs, device)
    validation = load_split(rows, "validation", features, mode)
    candidates = peak_candidates(model, validation, device)
    thresholds = []
    for k in range(2):
        grid = np.linspace(0.05, 0.95, 19).tolist()
        threshold = max(grid, key=lambda t: (class_metrics(validation, candidates, k, t)["f1"] or 0, t))
        thresholds.append(threshold)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mode": mode, "thresholds": thresholds,
                "hop_seconds": HOP, "seed": SEED}, checkpoint_dir / f"{mode}.pt")
    output = {"thresholds": dict(zip(KINDS, thresholds))}
    output["validation"] = {kind: class_metrics(validation, candidates, k, thresholds[k])
                            for k, kind in enumerate(KINDS)}
    test = load_split(rows, "test", features, mode)
    candidates = peak_candidates(model, test, device)
    output["test"] = {kind: class_metrics(test, candidates, k, thresholds[k]) for k, kind in enumerate(KINDS)}
    output["test_per_song"] = {
        key: {kind: class_metrics({key: test[key]}, candidates, k, thresholds[k]) for k, kind in enumerate(KINDS)}
        for key in test
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("experiments/results/maestro_e_pilot")
    parser.add_argument("--manifest", type=Path, default=root / "manifest.csv")
    parser.add_argument("--features", type=Path, default=Path("experiments/outputs/maestro_e_features"))
    parser.add_argument("--checkpoints", type=Path, default=Path("experiments/outputs/maestro_e_models"))
    parser.add_argument("--out", type=Path, default=root / "neural.json")
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1 or not torch.cuda.is_available():
        parser.error("A CUDA device and at least one epoch are required.")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with args.manifest.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if (len({r["sample_id"] for r in rows}) != len(rows)
            or len({(r["composer"], r["title"]) for r in rows}) != len(rows)):
        parser.error("The pilot expects a distinct work and performance on every row.")
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "seed": SEED,
              "epochs": args.epochs, "hop_seconds": HOP, "onset_tolerance_seconds": 0.05, "models": {}}
    for mode in MODES:
        report["models"][mode] = experiment(rows, args.features, mode, args.epochs, args.checkpoints)
        print(mode, report["models"][mode]["test"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
