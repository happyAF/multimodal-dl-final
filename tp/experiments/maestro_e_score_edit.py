"""Remove one confirmed score onset, keeping the diagnostic recording and DTW map fixed."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.maestro_e_baseline import matched_onsets
from experiments.maestro_e_train import ErrorDetector, HOP, KINDS, peak_candidates
from src.events import load_midi


SAMPLE = "MIDI-UNPROCESSED_01-03_R1_2014_MID--AUDIO_01_R1_2014_wav--1"
OUT = Path("experiments/outputs")
ONSET_TOL = 0.05


def select_target(score, correct, actual, labelled_errors):
    # Selection uses independent annotations and is made before inference.
    for note in correct:
        if note.onset >= 8:
            break
        if not 21 <= note.pitch <= 108 or np.any(abs(labelled_errors[:, 1] - note.onset) <= 0.30):
            continue
        frames = np.flatnonzero(score[:, note.pitch - 21])
        near = frames[abs(frames * HOP - note.onset) <= 0.30]
        nearby_played = [n for n in actual if n.pitch == note.pitch and abs(n.onset - note.onset) <= 0.30]
        if len(near) == len(nearby_played) == 1:
            if abs(near[0] * HOP - note.onset) <= ONSET_TOL and abs(nearby_played[0].onset - note.onset) <= .005:
                return note, int(near[0]), nearby_played[0].onset
    raise ValueError("No diagnostic note satisfies the preselected isolation and timing criteria")


def main():
    sample = Path("data/maestro_e") / SAMPLE
    with np.load(OUT / "maestro_e_features" / f"{SAMPLE}.npz", allow_pickle=False) as data:
        audio, score = data["audio"], data["score"]
        labelled_errors = np.vstack((data["missing_events"], data["extra_events"]))
        if not np.isclose(float(data["hop_seconds"]), HOP):
            raise ValueError("Diagnostic feature hop differs from the model's time grid")
    note, frame, played_time = select_target(
        score, load_midi(sample / "correct.mid", annotate=False),
        load_midi(sample / "performance.mid", annotate=False), labelled_errors,
    )
    edited = score.copy()
    edited[frame, note.pitch - 21] = 0
    assert np.count_nonzero(score != edited) == 1

    weights = OUT / "maestro_e_models/joint.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if state["mode"] != "joint" or not np.isclose(state["hop_seconds"], HOP):
        raise ValueError("A joint checkpoint with matching hop is required")
    model = ErrorDetector().to("cuda")
    model.load_state_dict(state["state_dict"])
    examples = {}
    for name, roll in (("original", score), ("edited", edited)):
        inputs = torch.from_numpy(np.stack((audio, roll)).astype(np.float32))
        examples[name] = (inputs, None, None)
    candidates = peak_candidates(model, examples, "cuda")
    result = {
        "sample": SAMPLE, "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(),
        "intervention": "remove one aligned score onset; original CQT and estimated DTW map held fixed",
        "selection": "first correct note before 8s with a unique same-pitch score and played note within 300ms, aligned score within 50ms, confirming played MIDI within 5ms, no labelled error of any pitch within 300ms",
        "pitch": note.pitch, "aligned_score_frame": frame, "aligned_score_seconds": frame * HOP,
        "correct_label_seconds": note.onset, "performed_midi_seconds": played_time,
        "expected": "extra onset at the confirmed played pitch/time after editing",
        "classes": {},
    }
    for k, kind in enumerate(KINDS):
        threshold = state["thresholds"][k]
        details = {"threshold": threshold}
        others = {}
        for name in examples:
            peaks = candidates[name][k]
            local = [p for p, pitch, t in peaks if pitch == note.pitch and abs(t - note.onset) <= ONSET_TOL]
            detected = [(pitch, t) for p, pitch, t in peaks if p >= threshold]
            others[name] = [(pitch, t) for pitch, t in detected
                            if kind != "extra" or pitch != note.pitch or abs(t - note.onset) > ONSET_TOL]
            details[name] = {
                "total_events": len(detected), "target_peak": max(local, default=None),
                "target_detected": any(p >= threshold for p in local),
            }
        shared = matched_onsets(others["original"], others["edited"], ONSET_TOL)
        details["other_events_added"] = len(others["edited"]) - shared
        details["other_events_removed"] = len(others["original"]) - shared
        result["classes"][kind] = details
    extra = result["classes"]["extra"]
    result["expected_flip_observed"] = (not extra["original"]["target_detected"] and extra["edited"]["target_detected"])
    output = Path("experiments/results/maestro_e_pilot/score_edit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["expected_flip_observed"], result["classes"], output)


if __name__ == "__main__":
    main()
