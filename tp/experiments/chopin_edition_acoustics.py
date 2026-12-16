"""Check three selected score-edition disagreements against the original Chopin MP3.

Run from tp with the same project Python as performance_demo prepare:
    python -m experiments.chopin_edition_acoustics --ffmpeg /path/to/ffmpeg
The two previously prepared Chopin pair bundles supply the attack locations.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from src.events import load_midi
from src.score import load_reference


ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / 'data/recordings/audio/즉흥환상곡.mp3'
SCORES = {
    'mxl': ROOT / 'data/scores/fantaisie_impromptu.mxl',
    'midi': ROOT / 'data/midi/chopin_fantaisie-impromptu.mid',
}
ARTIFACTS = ROOT / 'experiments/outputs/performance_demo/chopin_recording'
TRANSCRIPTION = ARTIFACTS / 'transkun.mid'
BUNDLES = {'mxl': ARTIFACTS / 'mxl_pairs.npz', 'midi': ARTIFACTS / 'pairs.npz'}
OUT = ROOT / 'experiments/results/chopin_listening/acoustic_checks.json'
RATE = 22_050
FFT_SIZE = 32_768
WINDOWS_MS = (50, 70, 90)
# Score location, pitch in MXL, pitch in MIDI, then the edition whose
# alignment generated the timing of the contrasting transcribed note.
CASES = (
    (10, 1.5, 69, 70, 'midi'),
    (22, 3.0, 73, 69, 'mxl'),
    (34, 1.0, 52, 49, 'midi'),
)


def fingerprint(path):
    with path.open('rb') as stream:
        return {'file': str(path.relative_to(ROOT)), 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}


def read_candidates(edition, hashes):
    with np.load(BUNDLES[edition], allow_pickle=False) as bundle:
        meta = json.loads(bundle['metadata'].item())
        for field, source in [('audio', 'recording'), ('transcription', 'transcription'), ('score', edition)]:
            if meta[field + '_sha256'] != hashes[source]['sha256']:
                raise ValueError(f'{edition} alignment uses a different {source}')
        return list(zip(json.loads(bundle['positions'].item()), bundle['pair_ref_id'],
                        bundle['pair_expected_pitch'], bundle['pair_played_pitch'],
                        bundle['pair_played_time'], strict=True))


def fundamental_ratio(samples, time, duration_ms, mxl_pitch, midi_pitch):
    start = round(time * RATE)
    length = round(duration_ms * RATE / 1000)
    clip = samples[start:start + length]
    if len(clip) != length:
        raise ValueError('Window falls outside the recording')
    power = np.abs(np.fft.rfft(clip * np.hanning(length), n=FFT_SIZE)) ** 2
    frequencies = np.fft.rfftfreq(FFT_SIZE, d=1 / RATE)
    hz = [440 * 2 ** ((pitch - 69) / 12) for pitch in (mxl_pitch, midi_pitch)]
    a, b = np.interp(hz, frequencies, power)
    if min(a, b) <= 0:
        raise ValueError('Undefined power ratio')
    return round(float(10 * np.log10(a / b)), 2)


def run(ffmpeg):
    hashes = {key: fingerprint(path) for key, path in
              {'recording': RECORDING, 'transcription': TRANSCRIPTION, **SCORES}.items()}
    candidates = {edition: read_candidates(edition, hashes) for edition in SCORES}
    notes = {edition: {(n.measure, n.beat, n.pitch) for n in load_reference(path)}
             for edition, path in SCORES.items()}
    played = load_midi(TRANSCRIPTION, annotate=False)
    pcm = subprocess.check_output([ffmpeg, '-nostdin', '-v', 'error', '-i', str(RECORDING),
                                   '-map', '0:a:0', '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-'])
    samples = np.frombuffer(pcm, dtype='<f4')
    rows = []
    for bar, beat, mxl_pitch, midi_pitch, source in CASES:
        pitches = {'mxl': mxl_pitch, 'midi': midi_pitch}
        for edition, pitch in pitches.items():
            if (bar, beat, pitch) not in notes[edition]:
                raise ValueError(f'{edition} is missing note {bar}/{beat}/{pitch}')
        alternate = midi_pitch if source == 'mxl' else mxl_pitch
        hits = [(str(ref), float(t)) for pos, ref, score_pitch, detected, t in candidates[source]
                if (pos['bar'], pos['beat'], score_pitch, detected) == (bar, beat, pitches[source], alternate)]
        if len(hits) != 1:
            raise ValueError(f'Expected one alignment event at {bar}/{beat}')
        ref_id, t = hits[0]
        if not any(n.pitch == alternate and abs(n.onset - t) < 1e-6 for n in played):
            raise ValueError(f'Missing transcription onset at {t}')
        rows.append({'measure': bar, 'beat_quarter_note_units': beat, 'mxl_pitch': mxl_pitch,
                     'midi_pitch': midi_pitch, 'transcribed_pitch': alternate, 'onset_seconds': t,
                     'alignment_edition': source, 'alignment_ref_id': ref_id, 'measurements': [
                         {'window_ms': ms, 'mxl_minus_midi_db': fundamental_ratio(samples, t, ms, mxl_pitch, midi_pitch)}
                         for ms in WINDOWS_MS]})
    return {
        'scope': 'Three selected note-level score disagreements in measures 1–40 through quarter-note beat 3.5.',
        'selection': 'Descriptive spot checks of three edition-dependent DTW proposals; six notated pitches differ in the excerpt.',
        'measurement': 'Mono PCM, 22050 Hz. Hann window starting at the transcribed onset. '
                       '32768-point real FFT. Interpolate power at the two equal-tempered fundamentals (A4 = 440 Hz). '
                       'Report 10 log10(MXL power / MIDI power). Positive values favor the MXL frequency.',
        'interpretation': 'Other voices, harmonics and sustain contribute to the same frequencies. '
                          'Measurements provide acoustic context and do not determine reviewer labels or performance accuracy.',
        'inputs': hashes, 'alignments': {k: fingerprint(v) for k, v in BUNDLES.items()}, 'checks': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    result = run(args.ffmpeg)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    main()
