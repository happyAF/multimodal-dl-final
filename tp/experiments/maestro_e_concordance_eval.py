"""Calibrate on fresh validation works and evaluate frozen candidate filters on fresh test works."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from experiments.maestro_e_verifier_eval import GRID, KINDS, _counts, _inputs, evaluate


RESULTS = Path("experiments/results/maestro_e_concordance")
OUTPUTS = Path("experiments/outputs")
PREVIOUS = OUTPUTS / "maestro_e_verifiers/joint.pt"
NEW_MODELS = OUTPUTS / "maestro_e_concordance_models"
MODES = ("metadata", "metadata_audio", "metadata_score", "joint")
PASS_ALL = dict.fromkeys(KINDS, 0.)


def guarded_thresholds(songs, probabilities):
    """Retain ≥95% pooled and ≥90% in every represented work, separately for each type."""
    by_work = _inputs(songs, probabilities)
    cutoffs = dict(PASS_ALL)
    for name in KINDS:
        groups = [work[name] for work in by_work.values()]
        original_tp = np.array([_counts(group, 0)[0] for group in groups])
        if original_tp.sum() == 0:
            continue
        best = None
        for threshold in GRID:
            per_work = np.stack([_counts(group, threshold) for group in groups])
            tp, fp, fn = per_work.sum(axis=0)
            if 100 * tp < 95 * original_tp.sum() or np.any(100 * per_work[:, 0] < 90 * original_tp):
                continue
            choice = (2 * tp / (2 * tp + fp + fn), tp, -fp, -threshold)
            if best is None or choice > best:
                cutoffs[name], best = threshold, choice
    return cutoffs


def event_metrics(songs, probabilities, thresholds):
    from sklearn.metrics import average_precision_score

    result = evaluate(songs, probabilities, thresholds)
    rank = {}
    for index, name in enumerate(KINDS):
        masks = {sid: song["kind"] == index for sid, song in songs.items()}
        target = np.concatenate([songs[sid]["target"][mask] for sid, mask in masks.items()])
        scores = np.concatenate([probabilities[sid][mask] for sid, mask in masks.items()])
        rank[name] = {"candidates": len(target), "positive": int(target.sum()),
                      "average_precision": float(average_precision_score(target, scores)) if target.any() else None}
    result["candidate_ranking"] = rank
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    stream = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False, encoding="utf-8")
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def previous_model():
    import torch
    from experiments.maestro_e_verifier_train import CandidateVerifier

    checkpoint = torch.load(PREVIOUS, map_location="cpu", weights_only=True)
    model = CandidateVerifier(len(checkpoint["meta_names"]), checkpoint["mode"]).to("cuda")
    model.load_state_dict(checkpoint["state_dict"])
    return model, checkpoint["thresholds"]


def run(args):
    import torch
    from experiments.maestro_e_concordance_train import load_model, predict
    from experiments.maestro_e_verifier_train import load_songs, predict as previous_predict

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    with args.manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {r['split'] for r in rows} != {'validation', 'test'} or len(rows) != len({r['sample_id'] for r in rows}):
        raise ValueError("Provide distinct fresh validation and test samples.")
    checkpoints = {mode: NEW_MODELS / f"{mode}.pt" for mode in MODES}
    signature = {"manifest_sha256": digest(args.manifest), "previous_checkpoint_sha256": digest(PREVIOUS),
                 "checkpoint_sha256": {k: digest(v) for k, v in checkpoints.items()},
                 "protocol_sha256": digest(RESULTS / "protocol.md")}
    modules = ("maestro_e_concordance_inputs", "maestro_e_concordance_train", "maestro_e_concordance_eval",
               "maestro_e_verifier_train", "maestro_e_verifier_eval", "maestro_e_verifier_features", "maestro_e_baseline")
    signature['code_sha256'] = {name: digest(Path(__file__).with_name(name + '.py')) for name in modules}
    calibrating = args.action == "calibrate"
    thresholds = {}
    if not calibrating:
        frozen = json.loads(args.calibration.read_text(encoding="utf-8"))
        if signature != frozen['signature']:
            raise ValueError("Frozen calibration inputs differ from the requested evaluation.")
        thresholds = frozen['thresholds']
    split = "validation" if calibrating else "test"
    songs = load_songs(rows, split, args.features)
    model, previous_cutoffs = previous_model()
    old = previous_predict(model, songs)
    all_scores = {"dtw": {sid: np.ones(len(song["kind"])) for sid, song in songs.items()},
                  "previous_frozen": old, "previous_recalibrated": old}
    for mode, path in checkpoints.items():
        all_scores[mode] = predict(load_model(path, device="cuda"), songs)
    if calibrating:
        thresholds.update(dtw=PASS_ALL.copy(), previous_frozen=previous_cutoffs)
        for mode, probs in all_scores.items():
            if mode not in thresholds:
                thresholds[mode] = guarded_thresholds(songs, probs)
    results = {key: event_metrics(songs, probs, thresholds[key]) for key, probs in all_scores.items()}
    report = {"signature": signature, "split": split, "works": len(songs), "device": torch.cuda.get_device_name(),
              "thresholds": thresholds, "models": results}
    if not calibrating:
        report['calibration_sha256'] = digest(args.calibration)
    destination = args.calibration if calibrating else args.out
    write_json(destination, report)
    print(f"{split}: {len(songs)} works -> {destination}")
    print(json.dumps(thresholds), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "test"))
    parser.add_argument("--manifest", type=Path, default=RESULTS / "manifest.csv")
    parser.add_argument("--features", type=Path, default=OUTPUTS / "maestro_e_verifier_features")
    parser.add_argument("--calibration", type=Path, default=RESULTS / "calibration.json")
    parser.add_argument("--out", type=Path, default=RESULTS / "test.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
