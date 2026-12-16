"""Train pitch-centred per-candidate classifiers using only the original train and validation works."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.maestro_e_concordance_inputs import MODES, cell_weights, design_matrix
from experiments.maestro_e_verifier_train import OUTPUTS, RESULTS, SEED, load_songs


CHECKPOINTS = OUTPUTS / "maestro_e_concordance_models"
TRAINING_SUMMARY = Path("experiments/results/maestro_e_concordance/training.json")


class ConcordanceVerifier(nn.Module):
    def __init__(self, mode, meta_names, width):
        super().__init__()
        self.mode = mode
        self.meta_names = tuple(meta_names)
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.network = nn.Sequential(
            nn.Linear(width, 48), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 2),
        )

    def forward(self, data, kind):
        normalized = (data - self.mean) / self.scale
        return self.network(normalized).gather(1, kind[:, None]).squeeze(1)


def load_model(path, device="cuda"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    model = ConcordanceVerifier(checkpoint["mode"], checkpoint["meta_names"], state["mean"].numel())
    model.load_state_dict(state)
    return model.to(device).eval()


def check_names(song, expected):
    if tuple(song["meta_names"]) != tuple(expected):
        raise ValueError("Metadata names/order differ from the training schema.")


@torch.inference_mode()
def predict(model, songs):
    model.eval()
    device = model.mean.device
    scores = {}
    for sid, song in songs.items():
        check_names(song, model.meta_names)
        data = torch.as_tensor(design_matrix(song, model.mode), device=device)
        kind = torch.as_tensor(song["kind"], dtype=torch.long, device=device)
        scores[sid] = model(data, kind).sigmoid().cpu().numpy()
    return scores


def dataset(songs, mode, meta_names, device):
    for song in songs.values():
        check_names(song, meta_names)
    matrix = torch.as_tensor(np.concatenate([design_matrix(s, mode) for s in songs.values()]), device=device)
    kind = torch.as_tensor(np.concatenate([s["kind"] for s in songs.values()]), dtype=torch.long, device=device)
    target = torch.as_tensor(np.concatenate([s["target"] for s in songs.values()]), dtype=torch.float32, device=device)
    weights = np.concatenate([cell_weights(s["kind"], s["target"]) for s in songs.values()])
    if not len(weights):
        raise ValueError("Training and validation must both have labelled candidates.")
    weight = torch.as_tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    return matrix, kind, target, weight


def objective(model, data, kind, target, weight):
    return (F.binary_cross_entropy_with_logits(model(data, kind), target, reduction="none") * weight).mean()


def fit(mode, train, val, epochs, dst):
    torch.manual_seed(SEED)
    names = next(iter(train.values()))["meta_names"].tolist()
    data, kind, target, weight = dataset(train, mode, names, "cuda")
    development = dataset(val, mode, names, "cuda")
    model = ConcordanceVerifier(mode, names, data.shape[1]).to("cuda")
    model.mean.copy_(data.mean(dim=0))
    model.scale.copy_(data.std(dim=0, unbiased=False).clamp_min(0.02))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    best, best_epoch, selected = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(kind), device=data.device).split(192):
            loss = objective(model, data[idx], kind[idx], target[idx], weight[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            score = float(objective(model, *development))
        if score < best:
            best, best_epoch = score, epoch
            selected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if selected is None:
        raise ValueError("No finite validation objective was observed.")
    checkpoint = {"state_dict": selected, "mode": mode, "meta_names": names, "epoch": best_epoch, "seed": SEED}
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as stream:
        staged = Path(stream.name)
        torch.save(checkpoint, stream)
    try:
        os.replace(staged, dst)
    finally:
        staged.unlink(missing_ok=True)
    return {"epoch": best_epoch, "development_balanced_bce": best,
            "features": data.shape[1], "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=RESULTS / "manifest.csv")
    parser.add_argument("--features", type=Path, default=OUTPUTS / "maestro_e_verifier_features")
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    parser.add_argument("--out", type=Path, default=TRAINING_SUMMARY)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1 or not torch.cuda.is_available():
        parser.error("Training requires CUDA and a positive epoch budget.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with args.manifest.open(newline="", encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    training_rows = [r for r in rows if r["split"] in ("train", "validation")]
    if len({r["sample_id"] for r in training_rows}) != len(training_rows):
        parser.error("Found duplicate recordings across training or development.")
    train = load_songs(training_rows, "train", args.features)
    val = load_songs(training_rows, "validation", args.features)
    if not train or not val:
        parser.error("Training requires nonempty train and validation splits.")
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    summary = {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
               "seed": SEED, "epochs": args.epochs, "train_ids": list(train), "development_ids": list(val),
               "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(), "models": {}}
    for mode in MODES:
        summary["models"][mode] = fit(mode, train, val, args.epochs, args.checkpoints / f"{mode}.pt")
        print(mode, summary["models"][mode], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)


if __name__ == "__main__":
    main()
