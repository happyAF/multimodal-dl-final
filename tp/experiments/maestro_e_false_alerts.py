"""Count all frozen detectors' alerts in the same active, error-free held-out windows."""

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.maestro_e_baseline import GUARD_SECONDS, WINDOW_SECONDS, count_alerts
from experiments.maestro_e_train import ErrorDetector, KINDS, MODES, load_split, peak_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/results/maestro_e_pilot"))
    parser.add_argument("--outputs", type=Path, default=Path("experiments/outputs"))
    args = parser.parse_args()
    with (args.results / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    classical = json.loads((args.results / "dtw.json").read_text())
    neural = json.loads((args.results / "neural.json").read_text())["models"]
    test_ids = [r["sample_id"] for r in rows if r["split"] == "test"]
    windows = {sid: classical["by_id"][sid]["clean"]["windows_s"] for sid in test_ids}
    seconds = sum(end - start for bins in windows.values() for start, end in bins)
    counts = {"dtw": {sid: classical["by_id"][sid]["clean"]["alerts"] for sid in test_ids}}
    device = torch.device("cuda")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for mode in MODES:
        state = torch.load(args.outputs / "maestro_e_models" / f"{mode}.pt", map_location=device,
                           weights_only=True)
        if state["mode"] != mode or state["thresholds"] != [neural[mode]["thresholds"][k] for k in KINDS]:
            raise ValueError(f"Frozen thresholds or mode differ: {mode}")
        model = ErrorDetector().to(device)
        model.load_state_dict(state["state_dict"])
        songs = load_split(rows, "test", args.outputs / "maestro_e_features", mode)
        peaks = peak_candidates(model, songs, device)
        counts[mode] = {}
        for sid in test_ids:
            predictions = {}
            for ix, kind in enumerate(KINDS):
                predictions[kind] = [(pitch, t) for prob, pitch, t in peaks[sid][ix]
                                     if prob >= state["thresholds"][ix]]
                saved = neural[mode]["test_per_song"][sid][kind]
                if len(predictions[kind]) != saved["tp"] + saved["fp"]:
                    raise ValueError(f"Frozen prediction count differs: {mode}, {sid}, {kind}")
            counts[mode][sid] = count_alerts(windows[sid], predictions)
    summary = {}
    for mode, per_song in counts.items():
        by_kind = {k: sum(row[k] for row in per_song.values()) for k in KINDS}
        total = sum(by_kind.values())
        summary[mode] = {**by_kind, "total": total, "per_min": 60 * total / seconds if seconds else None}
    report = {
        "split": "test", "window_seconds": WINDOW_SECONDS, "error_guard_seconds": GUARD_SECONDS,
        "criteria": "Complete non-overlapping windows from t=0, at least one correct-note onset, "
                    "no missing/extra onset in either window or guard. Alerts counted in [start,end).",
        "eligible_seconds": seconds, "windows_s_by_id": windows, "summary": summary, "counts_by_id": counts,
    }
    (args.results / "false_alerts.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
