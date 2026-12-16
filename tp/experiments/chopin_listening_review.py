"""Prepare a score-guided, blinded listening review of the existing Chopin GPU results."""

import argparse
import base64
import hashlib
import io
import json
import random
import re
import subprocess
import tempfile
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from experiments.maestro_e_pair_data import RATE, render
from experiments.maestro_e_pair_timing import timing_score
from experiments.performance_demo import digest, score_excerpt
from src.compare import compare
from src.events import load_midi
from src.score import load_reference


ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / 'data/recordings/audio/즉흥환상곡.mp3'
SCORE = ROOT / 'data/scores/fantaisie_impromptu.mxl'
MIDI_SCORE = ROOT / 'data/midi/chopin_fantaisie-impromptu.mid'
TRANSCRIPTION = ROOT / 'experiments/outputs/performance_demo/chopin_recording/transkun.mid'
CALIBRATION = ROOT / 'experiments/results/maestro_e_pair_contrast/calibration.json'
KEY = ROOT / 'experiments/results/chopin_listening/review_key.json'
REPORT = ROOT / 'reports/fantaisie_impromptu_listening.html'
WINDOW = (7.0, 13.0)


def load_pairs(path):
    page = path.read_text(encoding='utf-8')
    payload = re.search(r'<script id="result" type="application/json">(.*?)</script>', page, re.S)
    if not payload:
        raise ValueError(f'Missing pair results in {path}')
    return json.loads(payload[1])


def review_notes(mxl, midi, comparison):
    """Use MXL notation for every trial, even when only the other edition raised an alert."""
    timing = timing_score({'expected_time': [r['expected_time'] for r in mxl],
                           'played_time': [r['time'] for r in mxl]})
    threshold = json.loads(CALIBRATION.read_text())['thresholds']['timing']
    by_id = {r.ref.id: r for r in comparison.results if r.ref}
    records = {}
    for row, proximity in zip(mxl, timing, strict=True):
        match = by_id[row['ref_id']]
        n = match.ref
        if (match.kind != 'pitch' or n.pitch != row['expected'] or match.perf.pitch != row['played']
                or abs(match.perf.onset - row['time']) > 1e-6
                or abs(comparison.time_map(n.onset) - row['expected_time']) > 1e-6):
            raise ValueError('Current MXL alignment differs from the saved GPU report')
        records[n.id] = dict(kind='note', pool='mxl_rule', bar=n.measure, beat=n.beat, expected=n.pitch,
                             time=row['expected_time'], played=row['played'], played_time=row['time'],
                             rule=True, timing=bool(proximity >= threshold), joint=row['retained'])

    for row in midi:
        if not row['retained']:
            continue
        at_beat = [r.ref for r in comparison.results if r.ref and
                   (r.ref.measure, r.ref.beat) == (row['bar'], row['beat'])]
        # If the editions spell different pitches here, anchor to the written MXL note
        # matching the performed pitch from the MIDI report. Do not move to another beat.
        targets = [n for n in at_beat if n.pitch == row['expected']]
        if not targets:
            targets = [n for n in at_beat if n.pitch == row['played']]
        if len(targets) != 1:
            raise ValueError(f'Ambiguous cross-edition target at {row["bar"]}, {row["beat"]}')
        n = targets[0]
        if n.id not in records:
            records[n.id] = dict(kind='note', pool='midi_edition', bar=n.measure, beat=n.beat,
                                 expected=n.pitch, time=float(comparison.time_map(n.onset)),
                                 played=row['played'], played_time=row['time'],
                                 rule=False, timing=False, joint=False)
    return list(records.values())


def aligned_piano(notes, mapping, frames, folder):
    """Render the MXL score on the performance clock with one acoustic-piano preset."""
    events = []
    next_start = {}
    for n in reversed(sorted(notes, key=lambda note: note.onset)):
        start, stop = np.rint(mapping([n.onset, n.offset]) * RATE).astype(int)
        start = int(np.clip(start, 0, frames - 1))
        end = int(np.clip(stop, start + 1, frames))
        if n.pitch in next_start:
            end = min(end, next_start[n.pitch])
        if end > start:
            events.append(dict(start=start, end=end, pitch=n.pitch, velocity=75))
        next_start[n.pitch] = start
    path = folder / 'aligned.wav'
    render(events, frames + RATE, Path(str(files('pretty_midi') / 'TimGM6mb.sf2')), path)
    rate, samples = wavfile.read(path)
    if rate != RATE:
        raise ValueError('Unexpected reference sample rate')
    return samples[:frames]


def wav_clip(signal, start, end):
    clip = signal[round(start * RATE):round(end * RATE)].astype(np.float64)
    # Short fades avoid clicks at the excerpt edges. Match loudness for listening.
    ramp = np.linspace(0, 1, round(.008 * RATE))
    clip[:len(ramp)] *= ramp
    clip[-len(ramp):] *= ramp[::-1]
    peak = np.max(abs(clip))
    rms = np.sqrt(np.mean(clip ** 2))
    if not np.isfinite(rms) or rms == 0:
        raise ValueError('Empty or silent audition clip')
    clip *= min(30000 / peak, 3200 / rms)
    stream = io.BytesIO()
    wavfile.write(stream, RATE, np.rint(clip).astype('<i2'))
    return 'data:audio/wav;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    mxl, midi = [load_pairs(ROOT / 'reports' / name) for name in (
        'fantaisie_impromptu_mxl_pair_contrast.html', 'fantaisie_impromptu_pair_contrast.html')]
    meta = mxl['metadata']
    for key in ('audio_sha256', 'transcription_sha256', 'checkpoint_sha256', 'calibration_sha256',
                'duration', 'sections', 'end_beat', 'threshold'):
        if meta[key] != midi['metadata'][key]:
            raise ValueError(f'Reports differ on {key}')
    for path, expected in [(SCORE, meta['score_sha256']), (MIDI_SCORE, midi['metadata']['score_sha256']),
                           (RECORDING, meta['audio_sha256']), (TRANSCRIPTION, meta['transcription_sha256']),
                           (CALIBRATION, meta['calibration_sha256'])]:
        if digest(path) != expected:
            raise ValueError(f'Input changed since GPU inference: {path}')
    notes = score_excerpt(load_reference(SCORE), meta['sections'], meta['end_beat'])
    comparison = compare(notes, load_midi(TRANSCRIPTION, annotate=False))
    trials = review_notes(mxl['pairs'], midi['pairs'], comparison)
    audio = np.frombuffer(subprocess.check_output([args.ffmpeg, '-nostdin', '-v', 'error', '-i',
                          str(RECORDING), '-map', '0:a:0', '-ac', '1', '-ar', str(RATE),
                          '-f', 's16le', '-']), dtype='<i2')
    if abs(len(audio) / RATE - meta['duration']) > .01:
        raise ValueError('Decoded recording duration differs from the GPU report')
    for trial in trials:
        t = trial['time']
        trial.update(start=round(max(0, t - .85), 3), end=round(min(len(audio)/RATE, t + .95), 3))
    for row in mxl['pairs'] + midi['pairs']:
        if any(WINDOW[0] <= row[k] <= WINDOW[1] for k in ('time', 'expected_time')):
            raise ValueError('Selected listening window contains a rule candidate')
    trials.append(dict(kind='window', start=WINDOW[0], end=WINDOW[1]))
    random.Random(20261203).shuffle(trials)
    with tempfile.TemporaryDirectory() as tmp:
        piano = aligned_piano(notes, comparison.time_map, len(audio), Path(tmp))
    public_trials = []
    for i, trial in enumerate(trials, start=1):
        trial['id'] = f'T{i:02d}'
        public = {k: trial[k] for k in ('id', 'kind', 'start', 'end', 'time', 'bar', 'beat', 'expected') if k in trial}
        public['audio'] = wav_clip(audio, trial['start'], trial['end'])
        public['reference'] = wav_clip(piano, trial['start'], trial['end'])
        public_trials.append(public)
    public = dict(recording=RECORDING.name, score=SCORE.name, trials=public_trials)
    # Bind verdicts to the exact rendered clips, target definitions and frozen method decisions.
    review_id = 'chopin-' + hashlib.sha256(json.dumps([public, trials], sort_keys=True).encode()).hexdigest()[:16]
    public['review_id'] = review_id
    key = dict(review_id=review_id, trials=trials)
    template = Path(__file__).with_name('performance_listening_review.html').read_text(encoding='utf-8')
    if template.count('%%REVIEW_DATA%%') != 1:
        raise ValueError('Missing review template slot')
    REPORT.write_text(template.replace('%%REVIEW_DATA%%', json.dumps(public, ensure_ascii=False).replace('<', r'\u003c')),
                      encoding='utf-8')
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps(key, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'{REPORT}: {len(trials)} listening trials, {review_id}')


if __name__ == '__main__':
    main()
