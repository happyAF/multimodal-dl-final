"""Prepare paired inputs from exactly the pitch-substitution rows of the original matcher."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from experiments.maestro_e_features import OUTPUTS, audio_features, note_array, onset_grid
from experiments.maestro_e_verifier_features import event_metadata, local_patches
from src.compare import compare
from src.events import load_midi


RESULTS = Path('experiments/results/maestro_e_pairs')
RAW = OUTPUTS / 'maestro_e_pairs_data'
FEATURES = OUTPUTS / 'maestro_e_pair_features'
META_NAMES = ('expected_pitch', 'signed_pitch_gap', 'signed_onset_deviation', 'expected_duration',
              'expected_velocity', 'nearest_played_expected_pitch', 'played_density', 'score_density',
              'tempo_scale', 'played_pitch', 'played_duration', 'played_velocity', 'nearest_scored_played_pitch')


def pair_inputs(notes, played, audio, duration, comparison=None):
    if not notes or audio.ndim != 2 or not len(audio) or audio.shape[1] != 88:
        raise ValueError('Provide a reference and a piano-range CQT from the recording.')
    if comparison is None:
        comparison = compare(notes, played)
    mapping = comparison.time_map
    aligned = note_array(notes)
    aligned[:, 1] = mapping(aligned[:, 1])
    transcribed = note_array(played)
    roll, _ = onset_grid(aligned, len(audio), duration)
    cqt = np.minimum(audio / max(1e-6, float(np.quantile(audio, .99))), 4.)
    candidates = [row for row in comparison.results if row.kind == 'pitch']
    ref_id = np.array([r.ref.id for r in candidates], dtype=str)
    expected_pitch = np.array([r.ref.pitch for r in candidates], dtype=np.int16)
    played_pitch = np.array([r.perf.pitch for r in candidates], dtype=np.int16)
    expected_time = np.array([mapping(r.ref.onset) for r in candidates], dtype=np.float64)
    played_time = np.array([r.perf.onset for r in candidates], dtype=np.float64)
    meta = []
    for row, aligned_onset in zip(candidates, expected_time, strict=True):
        ref = event_metadata(row, 'missing', row.ref.pitch, aligned_onset, aligned, transcribed, mapping)
        perf = event_metadata(row, 'extra', row.perf.pitch, row.perf.onset, transcribed, aligned, mapping)
        meta.append([ref[0], *ref[2:], perf[0], *perf[4:7]])
    # Both pitch views share the observed onset. A time shift between the two branches
    # would otherwise remove evidence about the score / recording alignment.
    def paired_views(grid):
        return np.stack([local_patches(grid, pitch, played_time) for pitch in (expected_pitch, played_pitch)], axis=1)

    return dict(ref_id=ref_id, expected_pitch=expected_pitch, played_pitch=played_pitch,
                expected_time=expected_time, played_time=played_time,
                audio=paired_views(cqt), score=paired_views(roll),
                meta=np.asarray(meta, dtype=np.float32).reshape(len(candidates), len(META_NAMES)),
                meta_names=np.asarray(META_NAMES), duration_seconds=duration)


def file_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def extract(sample, output):
    wav, midi, score = (sample / name for name in ('performance.wav', 'transkun.mid', 'score.mid'))
    info = json.loads((sample / 'transkun.json').read_text())
    wav_hash, midi_hash, score_hash = map(file_hash, (wav, midi, score))
    if info['input'] != wav.name or info['input_sha256'] != wav_hash or info['midi_sha256'] != midi_hash:
        raise ValueError(f'Unverified transcription for {sample.name}')
    provenance = dict(wav_sha256=wav_hash, transcription_sha256=midi_hash, score_sha256=score_hash,
                      extractor_sha256=file_hash(Path(__file__)))
    if output.is_file():
        with np.load(output, allow_pickle=False) as saved:
            if all(key in saved and str(saved[key]) == value for key, value in provenance.items()):
                return
    cqt, duration = audio_features(wav)
    data = pair_inputs(load_midi(score, annotate=False), load_midi(midi, annotate=False), cqt, duration)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as stream:
        staged = Path(stream.name)
    try:
        np.savez_compressed(staged, sample_id=sample.name, **data, **provenance)
        os.replace(staged, output)
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=RESULTS / 'manifest.csv')
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--features', type=Path, default=FEATURES)
    parser.add_argument('--ready-only', action='store_true', help='Process only completed waveform transcriptions.')
    args = parser.parse_args()
    with args.manifest.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    completed = 0
    for row in rows:
        sid = row['sample_id']
        sample = args.raw / sid
        if args.ready_only and not (sample / 'transkun.json').is_file():
            continue
        extract(sample, args.features / f'{sid}.npz')
        completed += 1
    print(f'{completed}/{len(rows)} feature archives ready', flush=True)


if __name__ == '__main__':
    main()
