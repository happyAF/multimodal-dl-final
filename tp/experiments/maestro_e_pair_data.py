"""Render matched clean/edited piano excerpts with known score-to-played substitutions."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import wavfile

from experiments.maestro_e_verifier_data import catalogue_work
from src.events import load_midi, save_midi


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / 'experiments/results/maestro_e_pairs'
DATA = PROJECT / 'experiments/outputs/maestro_e_pairs_data'
RATE = 24000
WINDOW = 26.0
SEED = 7301
DELTAS = [-7, -5, -3, -2, -1, 1, 2, 3, 5, 7]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def work_rows():
    base = RESULTS.parent
    rows = []
    for name, splits in [('maestro_e_verifier', {'train', 'validation'}), ('maestro_e_concordance', {'test'})]:
        with (base / name / 'manifest.csv').open(encoding='utf-8', newline='') as stream:
            rows.extend(r for r in csv.DictReader(stream) if r['split'] in splits)
    keys = {catalogue_work(r['composer'], r['title']) for r in rows}
    if None in keys or len(keys) != len(rows) or len(rows) != 40:
        raise ValueError('Expected 40 different catalogue-identified works.')
    return rows


def serialize_score(source, destination, rng, start_fraction=None):
    notes = load_midi(source, annotate=False)
    duration = max(n.offset for n in notes)
    fraction = rng.uniform(.15, .65) if start_fraction is None else start_fraction
    if not 0 <= fraction <= 1 or duration <= WINDOW:
        raise ValueError('Invalid excerpt position or score too short for the excerpt.')
    start = float(fraction * (duration - WINDOW))
    clipped = [replace(n, onset=n.onset - start + .25, duration=min(n.duration, start + WINDOW - n.onset))
               for n in notes if start <= n.onset < start + WINDOW - .05]
    # Resolve same-key overlaps before MIDI serialization, preserving all distinguishable attacks.
    next_onset, distinct = {}, []
    for note in reversed(clipped):
        length = min(note.duration, next_onset.get(note.pitch, float('inf')) - note.onset - .008)
        if length >= .025:
            distinct.append(replace(note, duration=length))
            next_onset[note.pitch] = note.onset
    save_midi(list(reversed(distinct)), destination)
    return load_midi(destination, annotate=False), start


def expressive(notes, rng):
    scale = rng.uniform(.90, 1.10)
    phase = rng.uniform(0, 2*np.pi)
    rendered = []
    last = {}
    for n in notes:
        onset = .18 + n.onset * scale + .045 * np.sin(n.onset * .57 + phase) + rng.uniform(-.012, .012)
        start = int(round(onset * RATE))
        prev = last.get(n.pitch)
        if prev is not None:
            start = max(start, prev['start'] + 2)
            prev['end'] = min(prev['end'], start - 1)
        end = start + max(2, int(round(n.duration * scale * rng.uniform(.88, 1.02) * RATE)))
        event = dict(id=n.id, pitch=n.pitch, start=start, end=end,
                     velocity=int(np.clip(n.velocity + rng.integers(-6, 7), 30, 112)))
        rendered.append(event)
        last[n.pitch] = event
    return rendered


def choose_pitch(event, existing, rng):
    # An edited key must be distinguishable from all original and newly rendered notes.
    for delta in rng.permutation(DELTAS):
        p = int(event['pitch'] + delta)
        if not 21 <= p <= 108:
            continue
        if not any(other['pitch'] == p and other['end'] > event['start'] - .07 * RATE
                   and other['start'] < event['end'] + .07 * RATE for other in existing):
            return p
    return None


def altered(notes, clean, rng):
    source_by_id = {n.id: n for n in notes}
    by_id = {note['id']: dict(note) for note in clean}
    labels = dict(pairs=[], missing=[], extras=[])
    centers = []
    last_time = max(n['start'] for n in clean) / RATE
    eligible = [e for e in clean if .7 < e['start']/RATE < last_time - .7]
    # For each work generate ten explicitly paired pitch changes and four independent omissions.
    for idx in rng.permutation(len(eligible)):
        e = eligible[idx]
        t = e['start'] / RATE
        if any(abs(t - s) < .38 for s in centers):
            continue
        ref = source_by_id[e['id']]
        row = dict(ref_id=ref.id, ref_pitch=ref.pitch, expected_pitch=ref.pitch, ref_time=ref.onset, played_time=t)
        if len(labels['pairs']) < 10:
            pitch = choose_pitch(e, [*clean, *by_id.values()], rng)
            if pitch is None:
                continue
            by_id[e['id']]['pitch'] = pitch
            labels['pairs'].append(dict(row, played_pitch=pitch))
        else:
            labels['missing'].append(row)
            del by_id[e['id']]
        centers.append(t)
        if len(labels['missing']) == 4:
            break
    if len(labels['pairs']) != 10 or len(labels['missing']) != 4:
        raise ValueError('Excerpt has insufficient distinct injection sites.')

    # Insert four notes near separate retained score attacks. Prefer two attacks .1–.25s
    # from an omission to include temporally close, independently caused hard negatives.
    for extra_index in range(4):
        sources = [eligible[i] for i in rng.permutation(len(eligible)) if eligible[i]['id'] in by_id]
        if extra_index < 2:
            omitted = labels['missing'][extra_index]['played_time']
            sources.sort(key=lambda e: not .1 <= abs(e['start']/RATE - omitted) <= .25)
        for anchor in sources:
            t = anchor['start'] / RATE
            if min(abs(t - s) for s in centers) < .08:
                continue
            length = int(rng.uniform(.11, .31) * RATE)
            extra = dict(anchor, id=f'x{extra_index}', end=anchor['start'] + length)
            pitch = choose_pitch(extra, [*clean, *by_id.values()], rng)
            if pitch is None:
                continue
            extra['pitch'] = pitch
            by_id[extra['id']] = extra
            labels['extras'].append(dict(played_id=extra['id'], played_pitch=pitch, played_time=t,
                                         anchor_ref_id=anchor['id']))
            centers.append(t)
            break
    if len(labels['extras']) != 4:
        raise ValueError('Excerpt has insufficient independent insertion sites.')
    return list(by_id.values()), labels


def render(notes, frames, font, dest):
    from tinysoundfont import Synth
    synth = Synth(samplerate=RATE)
    bank = synth.sfload(str(font))
    synth.program_select(0, bank, 0, 0)
    events = [(n['start'], 1, n['pitch'], n['velocity']) for n in notes]
    events.extend((n['end'], 0, n['pitch'], 0) for n in notes)
    output = np.empty((frames, 2), dtype=np.float32)
    pos = 0
    for frame, on, p, v in sorted(events):
        if frame > pos:
            output[pos:frame] = np.frombuffer(synth.generate_simple(frame-pos), np.float32).reshape(-1, 2)
        if on:
            synth.noteon(0, p, v)
        else:
            synth.noteoff(0, p)
        pos = frame
    output[pos:] = np.frombuffer(synth.generate_simple(frames-pos), np.float32).reshape(-1, 2)
    mono = output.mean(axis=1)
    if np.abs(mono).max() >= 1 or np.mean(mono**2) < 1e-8:
        raise ValueError('Clipping or silent rendering detected.')
    wavfile.write(dest, RATE, np.rint(mono * 32767).astype('<i2'))


def generate():
    font = Path(str(files('pretty_midi') / 'TimGM6mb.sf2'))
    manifest = []
    for index, row in enumerate(work_rows()):
        work = row['sample_id']
        seed = int.from_bytes(hashlib.sha256(f'{SEED}:{work}'.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(seed)
        source = PROJECT / 'data/maestro_e' / work / 'score.mid'
        with tempfile.TemporaryDirectory(dir=DATA) as temp:
            staged = Path(temp)
            ref, start = serialize_score(source, staged / 'score.mid', rng)
            clean = expressive(ref, rng)
            edited, interventions = altered(ref, clean, rng)
            frames = max(e['end'] for e in [*clean, *edited]) + RATE
            clean_labels = dict(pairs=[], missing=[], extras=[])
            for condition, notes, labels in [('edited', edited, interventions), ('clean', clean, clean_labels)]:
                sid = f'{row["split"]}-{index + 1:02d}-{condition}'
                location = DATA / sid
                location.mkdir(exist_ok=True)
                (location / 'score.mid').write_bytes((staged / 'score.mid').read_bytes())
                render(notes, frames, font, staged / 'performance.wav')
                (staged / 'performance.wav').replace(location / 'performance.wav')
                (location / 'render_notes.json').write_text(json.dumps(notes) + '\n')
                truth = dict(
                    **labels, sample_id=sid, work_id=work, condition=condition, duration_s=frames / RATE,
                    renderer='tinysoundfont', renderer_version=version('tinysoundfont'), soundfont_sha256=sha(font),
                    upstream_score_sha256=sha(source), score_sha256=sha(location / 'score.mid'),
                    wav_sha256=sha(location / 'performance.wav'), render_notes_sha256=sha(location / 'render_notes.json'),
                )
                (location / 'truth.json').write_text(json.dumps(truth, indent=2) + '\n')
                manifest.append(dict(sample_id=sid, work_id=work, split=row['split'], condition=condition,
                                     composer=row['composer'], title=row['title'], excerpt_start_s=f'{start:.6f}',
                                     duration_s=f'{frames / RATE:.8f}', seed=seed, revision=row['revision']))
    temp = RESULTS / 'manifest.tmp'
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(manifest)
    temp.replace(RESULTS / 'manifest.csv')
    print(f'{len(manifest)} rendered clips', flush=True)


def audit():
    from collections import defaultdict
    with (RESULTS / 'manifest.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    totals = defaultdict(lambda: dict(works=0, clips=0, clean_seconds=0., edited_seconds=0., pairs=0,
                                     missing=0, extras=0, close_independent_extras=0, transcribed_notes=0))
    groups = defaultdict(list)
    for row in rows:
        groups[row['work_id']].append(row)
    if len(groups) != 40 or len(rows) != 80:
        raise ValueError('Unexpected benchmark size.')
    for work, variants in groups.items():
        edited, clean = sorted(variants, key=lambda row: row['condition'] == 'clean')
        assert [edited['condition'], clean['condition']] == ['edited', 'clean'] and edited['split'] == clean['split']
        assert sha(DATA / edited['sample_id'] / 'score.mid') == sha(DATA / clean['sample_id'] / 'score.mid')
        stats = totals[edited['split']]
        stats['works'] += 1
        normal = json.loads((DATA / clean['sample_id'] / 'render_notes.json').read_text())
        source = PROJECT / 'data/maestro_e' / work
        provenance = json.loads((source / 'provenance.json').read_text())
        upstream_sha = sha(source / 'score.mid')
        assert provenance['files']['score.mid']['sha256'] == upstream_sha
        assert provenance['sample_id'] == work and provenance['revision'] == edited['revision']
        for row in variants:
            folder = DATA / row['sample_id']
            truth = json.loads((folder / 'truth.json').read_text())
            trans = json.loads((folder / 'transkun.json').read_text())
            ref = {n.id: n for n in load_midi(folder / 'score.mid', annotate=False)}
            for key, name in [('score_sha256', 'score.mid'), ('wav_sha256', 'performance.wav'),
                              ('render_notes_sha256', 'render_notes.json')]:
                assert sha(folder / name) == truth[key]
            assert upstream_sha == truth['upstream_score_sha256']
            assert truth['sample_id'] == row['sample_id'] and truth['work_id'] == work
            assert truth['condition'] == row['condition']
            counts = [len(truth[name]) for name in ('pairs', 'missing', 'extras')]
            assert counts == ([10, 4, 4] if row['condition'] == 'edited' else [0, 0, 0])
            assert trans['input_sha256'] == truth['wav_sha256'] and trans['midi_sha256'] == sha(folder / 'transkun.mid')
            assert trans['cuda'] and trans['transkun'] == '2.0.1'
            assert abs(trans['duration_seconds'] - float(row['duration_s'])) < 1 / RATE
            assert trans['piano_notes'] == len(load_midi(folder / 'transkun.mid', annotate=False))
            expected = {n['id']: dict(n) for n in normal}
            actual = {n['id']: n for n in json.loads((folder / 'render_notes.json').read_text())}
            for p in truth['pairs'] + truth['missing']:
                n = ref[p['ref_id']]
                assert n.pitch == p['ref_pitch'] == p['expected_pitch'] == expected[n.id]['pitch']
                assert n.onset == p['ref_time']
                assert abs(expected[n.id]['start'] / RATE - p['played_time']) < 1e-8
                if 'played_pitch' in p:
                    assert n.pitch != p['played_pitch']
                    expected[n.id]['pitch'] = p['played_pitch']
                else:
                    del expected[n.id]
            for e in truth['extras']:
                n = actual[e['played_id']]
                assert n['pitch'] == e['played_pitch'] and n['start'] / RATE == e['played_time']
                assert e['anchor_ref_id'] in expected and n['id'] not in expected
                expected[n['id']] = n
                if min(abs(e['played_time'] - m['played_time']) for m in truth['missing']) <= .25:
                    stats['close_independent_extras'] += 1
            assert actual == expected
            stats['clips'] += 1
            stats['transcribed_notes'] += trans['piano_notes']
            stats[row['condition'] + '_seconds'] += trans['duration_seconds']
            for k in ('pairs', 'missing', 'extras'):
                stats[k] += len(truth[k])
    settings = ['transkun', 'torch', 'device', 'cuda_visible_devices', 'checkpoint_sha256', 'config_sha256']
    report = dict(manifest_sha256=sha(RESULTS / 'manifest.csv'), seed=SEED, sample_rate=RATE,
                  renderer=truth['renderer'], renderer_version=truth['renderer_version'],
                  soundfont_sha256=truth['soundfont_sha256'], upstream_revision=rows[0]['revision'],
                  splits=dict(totals), waveform_transcription={k: trans[k] for k in settings})
    (RESULTS / 'data_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(totals)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'audit'))
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True, parents=True)
    DATA.mkdir(exist_ok=True, parents=True)
    if args.command == 'generate':
        generate()
    else:
        audit()
