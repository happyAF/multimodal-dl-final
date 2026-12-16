"""Build local score and audio inputs around unchanged Transkun + DTW error candidates."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.maestro_e_baseline import active_clean_windows, error_onsets, matched_onsets
from experiments.maestro_e_features import (
    DATA_ROOT, HOP_SECONDS, LOW_PITCH, OUTPUTS, audio_features, note_array, onset_grid,
)
from src.compare import compare
from src.events import load_midi


KINDS = ("missing", "extra")
RADIUS = 12
TOLERANCE = 0.05
META_NAMES = (
    "pitch_norm", "paired_substitution", "signed_pair_pitch_gap", "signed_pair_onset_gap",
    "source_duration", "source_velocity", "nearest_same_pitch_opposite",
    "opposite_onset_density", "same_onset_density", "local_tempo_scale",
)


def local_patches(grid, pitches, times):
    """Extract 25 × 25 windows with zero outside the recording and piano range."""
    offsets = np.arange(-RADIUS, RADIUS + 1)
    frames = np.floor(np.asarray(times) / HOP_SECONDS + 0.5).astype(np.int64)
    t = frames[:, None] + offsets
    p = np.asarray(pitches, dtype=np.int64)[:, None] - LOW_PITCH + offsets
    time_ok = (t >= 0) & (t < grid.shape[0])
    pitch_ok = (p >= 0) & (p < grid.shape[1])
    excerpt = grid[t.clip(0, grid.shape[0] - 1)[:, :, None], p.clip(0, grid.shape[1] - 1)[:, None, :]]
    return np.where(time_ok[:, :, None] & pitch_ok[:, None, :], excerpt, 0).astype(np.float32)


def match_targets(candidates, labels, tolerance=TOLERANCE):
    """Maximize one-to-one matches per pitch, then minimize total onset error."""
    target = np.zeros(len(candidates), dtype=np.uint8)
    for pitch in np.unique(candidates[:, 0]):
        indices = np.flatnonzero(candidates[:, 0] == pitch)
        labelled = labels[labels[:, 0] == pitch, 1]
        if not len(labelled):
            continue
        onset = candidates[indices, 1][:, None]
        # Use the same inclusive interval convention as the published baseline scorer.
        valid = (onset - tolerance <= labelled) & (labelled <= onset + tolerance)
        distances = np.abs(onset - labelled)
        # One unusable assignment must cost more than any sum of valid offsets.
        penalty = 1 + tolerance * (1 + min(len(indices), len(labelled)))
        rows, cols = linear_sum_assignment(np.where(valid, distances, penalty))
        target[indices[rows[valid[rows, cols]]]] = 1
    return target


def event_metadata(row, kind, pitch, time, same, opposite, mapping):
    source = row.ref if kind == "missing" else row.perf
    paired = row.kind == "pitch"
    pitch_gap = row.perf.pitch - row.ref.pitch if paired else 0
    deviation = row.deviation if paired else 0.0
    other_times = opposite[opposite[:, 0] == pitch, 1]
    nearest = np.min(np.abs(other_times - time), initial=0.5)
    local_scale = max(0.01, float(mapping.slope(row.ref_time)))
    return [
        (pitch - 60) / 64, float(paired), np.clip(pitch_gap / 12, -1, 1),
        np.clip(deviation / 0.25, -1, 1), min(1, np.log1p(source.duration) / np.log(3)),
        (source.velocity or 0) / 127, nearest / 0.5,
        min(1, np.count_nonzero(np.abs(opposite[:, 1] - time) <= 0.05) / 8),
        min(1, np.count_nonzero(np.abs(same[:, 1] - time) <= 0.05) / 8),
        np.clip(np.log2(local_scale) / 2, -1, 1),
    ]


def candidate_inputs(score_notes, played, audio, duration, comparison=None):
    """Unlabelled inference entry point. Both inputs and all metadata come from score and WAV."""
    if not score_notes or not played or audio.ndim != 2 or not len(audio) or audio.shape[1] != 88:
        raise ValueError("Expected a score, a nonempty waveform transcription and an 88-pitch CQT.")
    if comparison is None:
        comparison = compare(score_notes, played)
    events = error_onsets(comparison)
    aligned = note_array(score_notes)
    aligned[:, 1] = comparison.time_map(aligned[:, 1])
    performed = note_array(played)
    score_grid, _ = onset_grid(aligned, len(audio), duration)
    # Preserve note-to-note intensity within each recording, including quiet onsets.
    normalizer = max(float(np.quantile(audio, 0.99)), 1e-6)
    audio_grid = np.minimum(audio / normalizer, 4.0)
    kinds, pitches, times, meta = [], [], [], []
    for k, name in enumerate(KINDS):
        same, opposite = (aligned, performed) if name == "missing" else (performed, aligned)
        source_rows = [r for r in comparison.results if r.kind in (name, "pitch")]
        for (pitch, time), row in zip(events[name], source_rows, strict=True):
            kinds.append(k)
            pitches.append(pitch)
            times.append(time)
            meta.append(event_metadata(row, name, pitch, time, same, opposite, comparison.time_map))
    return {
        "kind": np.asarray(kinds, dtype=np.uint8), "pitch": np.asarray(pitches, dtype=np.int16),
        "time": np.asarray(times, dtype=np.float64), "audio": local_patches(audio_grid, pitches, times),
        "score": local_patches(score_grid, pitches, times),
        "meta": np.asarray(meta, dtype=np.float32).reshape(-1, len(META_NAMES)),
        "meta_names": META_NAMES, "duration_seconds": duration, "hop_seconds": HOP_SECONDS,
    }


def extract(sample, transcription_dir, output):
    midi = transcription_dir / "transkun.mid"
    with (transcription_dir / "transkun.json").open(encoding="utf-8") as source:
        record = json.load(source)
    wav = sample / "performance.wav"
    with wav.open("rb") as source:
        wav_sha = hashlib.file_digest(source, "sha256").hexdigest()
    if (record["input"] != wav.name or record["input_sha256"] != wav_sha
            or record["midi_sha256"] != hashlib.sha256(midi.read_bytes()).hexdigest()):
        raise ValueError(f"Transcription provenance mismatch for {sample.name}")
    audio, duration = audio_features(wav)
    arrays = candidate_inputs(load_midi(sample / "score.mid", annotate=False),
                              load_midi(midi, annotate=False), audio, duration)
    arrays["sample_id"] = sample.name
    arrays["transcription_sha256"] = record["midi_sha256"]
    truth = np.zeros(len(arrays["kind"]), dtype=np.uint8)
    error_times = []
    for k, name in enumerate(KINDS):
        labels = note_array(load_midi(sample / f"{name}.mid", annotate=False))
        arrays[f"{name}_events"] = labels
        selected = arrays["kind"] == k
        candidates = np.column_stack((arrays["pitch"][selected], arrays["time"][selected]))
        truth[selected] = match_targets(candidates, labels)
        if truth[selected].sum() != matched_onsets(candidates, labels, TOLERANCE):
            raise ValueError(f"Candidate assignment disagrees with baseline count: {sample.name}, {name}")
        error_times.extend(labels[:, 1])
    arrays["target"] = truth
    correct_times = [n.onset for n in load_midi(sample / "correct.mid", annotate=False)]
    arrays["clean_windows"] = np.asarray(
        active_clean_windows(duration, correct_times, error_times), dtype=np.float64,
    ).reshape(-1, 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as stream:
        staged = Path(stream.name)
    try:
        np.savez_compressed(staged, **arrays)
        os.replace(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"{sample.name}: {len(truth)} candidates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--manifest", type=Path)
    choice.add_argument("--sample-id")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--transcription-root", type=Path, default=OUTPUTS / "maestro_e_baseline")
    parser.add_argument("--out", type=Path, default=OUTPUTS / "maestro_e_verifier_features")
    args = parser.parse_args()
    if args.manifest:
        with args.manifest.open(newline="", encoding="utf-8") as source:
            ids = [row["sample_id"] for row in csv.DictReader(source)]
    else:
        ids = [args.sample_id]
    if not ids or len(ids) != len(set(ids)):
        parser.error("Provide one or more distinct samples.")
    for sample_id in ids:
        if not sample_id or Path(sample_id).name != sample_id or sample_id in (".", ".."):
            parser.error(f"Invalid sample ID {sample_id!r}")
        extract(args.data_root / sample_id, args.transcription_root / sample_id,
                args.out / f"{sample_id}.npz")


if __name__ == "__main__":
    main()
