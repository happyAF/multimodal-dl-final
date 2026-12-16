"""Make pitch-aligned score, acoustic and target arrays for the paired pilot.

Run from the project root, e.g. python -m experiments.maestro_e_features
--manifest experiments/results/maestro_e_pilot/manifest.csv. Each recording
requires a Transkun MIDI inferred from its waveform for coarse alignment.
"""

import argparse
import csv
import os
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.align import dtw_align
from src.events import load_midi
from src.maestro_e_fetch import ROOT as DATA_ROOT


SAMPLE_RATE = 12_800
HOP = 256
HOP_SECONDS = HOP / SAMPLE_RATE
LOW_PITCH = 21
N_PITCHES = 88
OUTPUTS = Path(__file__).resolve().parent / "outputs"


def audio_features(wav):
    samples, source_rate = sf.read(wav, dtype="float32", always_2d=True)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"Empty or non-finite audio in {wav}")
    duration = len(samples) / source_rate
    # Keep frame 0 centred on t=0, one frame per 20 ms, with no frame at EOF.
    frames = 1 + (len(samples) * SAMPLE_RATE - 1) // (source_rate * HOP)
    mono = samples.mean(axis=1)
    resampled = librosa.resample(mono, orig_sr=source_rate, target_sr=SAMPLE_RATE)
    cqt = librosa.cqt(
        resampled, sr=SAMPLE_RATE, hop_length=HOP, fmin=librosa.midi_to_hz(LOW_PITCH),
        n_bins=N_PITCHES, bins_per_octave=12, tuning=0.0, pad_mode="constant",
        dtype=np.complex64,
    )
    acoustic = np.ascontiguousarray(np.log1p(np.abs(cqt[:, :frames])).T)
    if acoustic.shape != (frames, N_PITCHES) or not np.isfinite(acoustic).all():
        raise ValueError(f"Invalid CQT shape or values for {wav}")
    return acoustic, duration


def note_array(notes):
    return np.array([(n.pitch, n.onset) for n in notes], dtype=np.float64).reshape(-1, 2)


def onset_grid(events, frames, duration):
    """Quantize valid events to their nearest frame, retaining raw labels separately."""
    if not np.isfinite(events).all():
        raise ValueError("Non-finite pitch or onset")
    pitches = events[:, 0]
    if np.any(pitches != np.floor(pitches)) or np.any((pitches < 0) | (pitches > 127)):
        raise ValueError("Invalid MIDI pitch")
    pitches = pitches.astype(int)
    times = events[:, 1]
    in_range = (pitches >= LOW_PITCH) & (pitches < LOW_PITCH + N_PITCHES)
    in_audio = (times >= 0) & (times < duration)
    keep = in_range & in_audio
    indices = np.floor(times[keep] / HOP_SECONDS + 0.5).astype(int).clip(0, frames - 1)
    grid = np.zeros((frames, N_PITCHES), dtype=np.uint8)
    grid[indices, pitches[keep] - LOW_PITCH] = 1
    # Above/below piano range, out of audio bounds, and merged duplicates.
    counts = (int((~in_range).sum()), int((~in_audio).sum()), int(keep.sum() - grid.sum()))
    return grid, counts


def aligned_score_events(score_notes, played):
    """Project score onsets onto the performance clock using only an audio transcription."""
    if not score_notes or not played:
        raise ValueError("Coarse alignment needs nonempty score and transcription inputs.")
    time_map = dtw_align(score_notes, played).time_map
    nominal = note_array(score_notes)
    aligned = nominal.copy()
    aligned[:, 1] = time_map(nominal[:, 1])
    return aligned


def extract_sample(sample, transcription, output):
    audio, duration = audio_features(sample / "performance.wav")
    score_notes = load_midi(sample / "score.mid", annotate=False)
    # The MIDI that rendered the WAV cannot be used as an acoustic alignment input.
    if transcription.resolve() == (sample / "performance.mid").resolve():
        raise ValueError("Coarse alignment requires a waveform-derived transcription")
    played = load_midi(transcription, annotate=False)
    aligned = aligned_score_events(score_notes, played)
    score, aligned_counts = onset_grid(aligned, len(audio), duration)
    nominal_score, nominal_counts = onset_grid(note_array(score_notes), len(audio), duration)
    arrays = {
        "sample_id": sample.name, "hop_seconds": HOP_SECONDS, "duration_seconds": duration,
        "audio": audio, "score": score, "nominal_score": nominal_score,
        "score_counts": aligned_counts, "nominal_score_counts": nominal_counts,
        "count_fields": ["outside_piano", "outside_audio", "frame_collisions"],
    }
    targets = []
    for kind in ("missing", "extra"):
        events = note_array(load_midi(sample / f"{kind}.mid", annotate=False))
        grid, counts = onset_grid(events, len(audio), duration)
        arrays[f"{kind}_events"] = events  # pitch, seconds on the performance clock
        arrays[f"{kind}_counts"] = counts
        targets.append(grid)
    arrays["targets"] = np.stack(targets)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as stream:
        stage = Path(stream.name)
    try:
        np.savez_compressed(stage, **arrays)
        os.replace(stage, output)
    finally:
        stage.unlink(missing_ok=True)
    print(f"{sample.name}: {len(audio)} frames, saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sample-id", help="Extract one downloaded sample")
    selection.add_argument("--manifest", type=Path, help="Extract all sample_id rows in a CSV")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--transcription-root", type=Path, default=OUTPUTS / "maestro_e_baseline")
    parser.add_argument("--out", type=Path, default=OUTPUTS / "maestro_e_features")
    args = parser.parse_args()
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig", newline="") as src:
            ids = [row["sample_id"] for row in csv.DictReader(src)]
    else:
        ids = [args.sample_id]
    if not ids or len(ids) != len(set(ids)):
        parser.error("Provide unique sample IDs and at least one sample")
    for sample_id in ids:
        if not sample_id or Path(sample_id).name != sample_id or sample_id in (".", ".."):
            parser.error(f"Invalid sample ID {sample_id!r}")
        extract_sample(
            args.data_root / sample_id,
            args.transcription_root / sample_id / "transkun.mid",
            args.out / f"{sample_id}.npz",
        )


if __name__ == "__main__":
    main()
