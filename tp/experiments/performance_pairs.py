"""Apply the frozen pair classifier to a score and recording, then render a listening report."""

import json
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]


def add_pairs_command(commands):
    parser = commands.add_parser("pairs", help="Show expected → played note pairs with synchronized playback.")
    parser.add_argument("--bundle", type=Path, required=True, help="Input bundle from prepare --pair-inputs.")
    parser.add_argument("--sequence-checkpoint", type=Path, help="Show candidate attention from a trained note encoder.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "experiments/outputs/maestro_e_pair_models/joint.pt")
    parser.add_argument("--calibration", type=Path, default=PROJECT / "experiments/results/maestro_e_pairs/calibration.json")


def pair_rows(inputs, positions, anchors, scores, cutoff):
    by_id = {anchor["id"]: anchor for anchor in anchors}
    rows = []
    for ref_id, expected, played, score_time, time, position, score in zip(
        inputs["ref_id"], inputs["expected_pitch"], inputs["played_pitch"], inputs["expected_time"],
        inputs["played_time"], positions, scores, strict=True,
    ):
        anchor = by_id.get(ref_id)
        if anchor is not None and anchor["pitch"] != expected:
            raise ValueError(f"Score and pair pitch differ for {ref_id}.")
        rows.append({"ref_id": str(ref_id), "expected": int(expected), "played": int(played),
                     "expected_time": float(score_time), "time": float(time), "score": float(score),
                     "retained": bool(float(score) >= cutoff), "vid": anchor.get("vid") if anchor else None,
                     **position})
    return sorted(rows, key=lambda row: (row["time"], row["expected"], row["played"]))


def sequence_predictions(data, path):
    import torch
    from experiments.note_transformer import NoteEncoder

    if "sequence" not in data:
        raise ValueError("Regenerate the pair bundle to include note sequences.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["mode"] != "attention":
        raise ValueError("The roll requires a self-attention checkpoint.")
    model = NoteEncoder("attention").eval()
    model.load_state_dict(ckpt["state"])
    x = torch.from_numpy(data["sequence"])
    if not len(x):
        return {}
    with torch.inference_mode():
        logits, weights = model(x)
    result = {}
    for ref, logit, weight, links in zip(data["pair_ref_id"], logits, weights, data["sequence_links"], strict=True):
        valid = (links[:,0] >= 0) | (links[:,2] >= 0)
        result[str(ref)] = dict(prob=logit.sigmoid().item(), cutoff=ckpt["threshold"],
                                notes=np.column_stack([links[valid], weight.numpy()[valid]]).round(5).tolist())
    return result


def render_pairs(args):
    import torch
    from experiments.maestro_e_pair_model import load_model, predict
    from experiments.performance_demo import digest, playback_inputs

    device = "cuda" if torch.cuda.is_available() else "cpu"
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    sha = digest(args.checkpoint)
    if calibration["split"] != "validation" or calibration["signature"]["checkpoint_sha256"]["joint"] != sha:
        raise ValueError("The joint checkpoint differs from the frozen validation calibration.")
    cutoff = float(calibration["thresholds"]["joint"])
    if not 0 <= cutoff <= 1:
        raise ValueError("Invalid pair decision threshold.")
    with np.load(args.bundle, allow_pickle=False) as data:
        if "pair_ref_id" not in data or "positions" not in data:
            raise ValueError("Build this bundle using prepare --pair-inputs.")
        arrays = {k.removeprefix("pair_"): data[k] for k in data.files if k.startswith("pair_")}
        roll = {key: data["roll_" + key].round(5).tolist() for key in ("guide", "played")
                if "roll_" + key in data}
        sequence_path = getattr(args, "sequence_checkpoint", None)
        sequence = sequence_predictions(data, sequence_path) if sequence_path else {}
        position = json.loads(data["positions"].item())
        meta, playback, svg, anchors = playback_inputs(data)
    scores = predict(load_model(args.checkpoint, device=device), arrays)
    rows = pair_rows(arrays, position, anchors, scores, cutoff)
    if sequence_path:
        for row in rows:
            row["sequence"] = sequence[row["ref_id"]]
        meta["sequence_checkpoint_sha256"] = digest(sequence_path)
    meta.pop("edit", None)
    meta.update(threshold=cutoff, checkpoint_sha256=sha, calibration_sha256=digest(args.calibration))
    payload = json.dumps({"metadata": meta, "pairs": rows, "roll": roll}, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("performance_pairs.html").read_text(encoding="utf-8")
    html = template.replace("%%PLAYBACK%%", playback).replace("%%NOTATION%%", svg).replace("%%DATA%%", payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"{args.out}: {len(rows)} rule pairs, {sum(row['retained'] for row in rows)} retained.")
