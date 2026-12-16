"""Generate and audit controlled neighbouring edit pairs using cached MAESTRO-E scores."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
from importlib.resources import files
import json
from pathlib import Path
import tempfile

import numpy as np

from experiments.maestro_e_pair_data import PROJECT, RATE, choose_pitch, expressive, render, serialize_score, sha
from experiments.maestro_e_verifier_data import catalogue_work
from src.events import load_midi

RESULTS = PROJECT / 'experiments/results/maestro_e_pair_contrast'
RAW = PROJECT / 'experiments/outputs/maestro_e_pair_contrast_data'
FEATURES = PROJECT / 'experiments/outputs/maestro_e_pair_contrast_features'
SEED = 12509
N_EDITS = 8


class PlacementError(ValueError):
    """The selected excerpt has too few non-colliding note edits."""


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as source:
        return list(csv.DictReader(source))


def catalogue(row):
    return catalogue_work(row['composer'], row['title'])


def select_works():
    history = read_rows(RESULTS.parent / 'maestro_e_pairs/manifest.csv')
    prior = {catalogue(row) for row in history}
    retained = read_rows(RESULTS.parent / 'maestro_e_verifier/manifest.csv')
    pilot = read_rows(RESULTS.parent / 'maestro_e_pilot/manifest.csv')
    test = [r for r in retained + pilot if r['split'] == 'test' and catalogue(r) not in prior]
    rows = [r for r in retained if r['split'] in ('train', 'validation')] + test
    keys = {catalogue(r) for r in rows}
    if None in keys or len(keys) != len(rows) or len(test) != 8:
        raise ValueError('Need 8 additional held-out works and a catalogue-distinct panel')
    return rows


def shifted(event, start):
    return dict(event, start=start, end=start + event['end'] - event['start'])


def causal_row(source, original):
    return dict(ref_id=source.id, ref_pitch=source.pitch, expected_pitch=source.pitch,
                ref_time=source.onset, original_onset=original['start'] / RATE)


def interventions(score, clean, rng):
    refs = {n.id: n for n in score}
    by_id = {n['id']: dict(n) for n in clean}
    last = max(n['start'] for n in clean)
    events = [e for e in clean if .5 * RATE < e['start'] < last - .5 * RATE]
    pairs, omitted, extra, lags, used, centers = [], [], [], [], set(), []

    def free(e):
        return e['id'] not in used and all(abs(e['start'] - t) > .32 * RATE for t in centers)

    # A separate still-played score note anchors the extra. Pitch gap is sampled
    # relative to the omission; that makes its link to the omission plausible.
    for i in rng.permutation(len(events)):
        target = events[i]
        if not free(target):
            continue
        anchors = [a for a in events if a['id'] != target['id'] and a['id'] not in used
                   and a['pitch'] != target['pitch'] and abs(a['start'] - target['start']) <= .19 * RATE]
        for j in rng.permutation(len(anchors)):
            anchor = anchors[j]
            jitter = int(round(rng.uniform(-.045, .045) * RATE))
            start = anchor['start'] + jitter
            lag = start - target['start']
            if not .016 * RATE <= abs(lag) <= .18 * RATE:
                continue
            candidate = dict(shifted(anchor, start), id=f'x{len(extra)}', pitch=target['pitch'])
            p = choose_pitch(candidate, [*clean, *by_id.values()], rng)
            if p is None:
                continue
            candidate['pitch'] = p
            del by_id[target['id']]
            by_id[candidate['id']] = candidate
            omitted.append(dict(causal_row(refs[target['id']], target), played_time=target['start'] / RATE))
            extra.append(dict(played_id=candidate['id'], played_pitch=p, played_time=start / RATE,
                              anchor_ref_id=anchor['id'], omitted_ref_id=target['id'], offset_frames=lag))
            used.update((target['id'], anchor['id']))
            centers.extend((target['start'], start))
            lags.append(lag)
            break
        if len(extra) == N_EDITS:
            break
    # The same signed sample offsets occur once in each class within each excerpt.
    lag_order = list(rng.permutation(lags))
    for i in rng.permutation(len(events)):
        target = events[i]
        if not lag_order or not free(target):
            continue
        lag = int(lag_order[-1])
        candidate = shifted(target, target['start'] + lag)
        p = choose_pitch(candidate, [*clean, *by_id.values()], rng)
        if p is None:
            continue
        candidate['pitch'] = p
        by_id[target['id']] = candidate
        pairs.append(dict(causal_row(refs[target['id']], target), played_pitch=p,
                          played_time=candidate['start'] / RATE, offset_frames=lag))
        used.add(target['id'])
        centers.extend((target['start'], candidate['start']))
        lag_order.pop()
    if len(pairs) != N_EDITS or len(extra) != N_EDITS:
        raise PlacementError(f'Insufficient edit positions, {len(pairs)} substitutions and {len(extra)} additions')
    return list(by_id.values()), dict(pairs=pairs, missing=omitted, extras=extra)


def generate():
    RAW.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    font = Path(str(files('pretty_midi') / 'TimGM6mb.sf2'))
    font_hash = sha(font)
    manifest = []
    for index, row in enumerate(select_works(), 1):
        work = row['sample_id']
        source = PROJECT / 'data/maestro_e' / work / 'score.mid'
        src_sha = sha(source)
        train = row['split'] == 'train'
        for take in range(2 if train else 1):
            excerpt = f"contrast-{row['split']}-{index:02d}-{take+1}"
            seed = int.from_bytes(hashlib.sha256(f'{SEED}|{work}|{take}'.encode()).digest()[:8], 'little')
            rng = np.random.default_rng(seed)
            with tempfile.TemporaryDirectory(dir=RAW) as temp:
                score_path = Path(temp) / 'score.mid'
                bounds = ((.01, .15), (.85, .99))[take] if train else (.15, .85)
                for attempt in range(20):
                    notes, start = serialize_score(source, score_path, rng, rng.uniform(*bounds))
                    clean = expressive(notes, rng)
                    try:
                        edited, labels = interventions(notes, clean, rng)
                        break
                    except PlacementError:
                        if attempt == 19:
                            raise
                frames = max(n['end'] for n in clean + edited) + RATE
                for condition, events, target in [('edited', edited, labels), ('clean', clean, dict(pairs=[], missing=[], extras=[]))]:
                    sid = f'{excerpt}-{condition}'
                    folder = RAW / sid
                    folder.mkdir(exist_ok=True)
                    score = folder / 'score.mid'
                    score.write_bytes(score_path.read_bytes())
                    wav = Path(temp) / 'performance.wav'
                    render(events, frames, font, wav)
                    wav.replace(folder / 'performance.wav')
                    log = folder / 'render_notes.json'
                    log.write_text(json.dumps(events) + '\n')
                    target.update(sample_id=sid, work_id=work, condition=condition, duration_s=frames / RATE,
                                  upstream_score_sha256=src_sha, score_sha256=sha(score), wav_sha256=sha(folder/'performance.wav'),
                                  render_notes_sha256=sha(log), soundfont_sha256=font_hash, renderer_version=version('tinysoundfont'))
                    (folder / 'truth.json').write_text(json.dumps(target, indent=2) + '\n')
                    manifest.append(dict(sample_id=sid, work_id=work, split=row['split'], condition=condition,
                                         excerpt_id=excerpt, composer=row['composer'], title=row['title'], seed=seed,
                                         excerpt_start_s=f'{start:.6f}', duration_s=f'{frames / RATE:.9f}', revision=row['revision']))
    path = RESULTS / 'manifest.csv'
    with path.with_suffix('.tmp').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(manifest[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(manifest)
    path.with_suffix('.tmp').replace(path)
    print(f'{len(manifest)} clips, manifest {sha(path)}', flush=True)


def audit():
    manifest = RESULTS / 'manifest.csv'
    rows = read_rows(manifest)
    works = select_works()
    assert len(rows) == 124 and len({r['sample_id'] for r in rows}) == 124
    expected_works = {(r['sample_id'], r['split']) for r in works}
    assert {(r['work_id'], r['split']) for r in rows} == expected_works
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['excerpt_id']].append(row)
    by_work = defaultdict(list)
    summary = defaultdict(Counter)
    offset_values = defaultdict(list)
    gap_values = defaultdict(lambda: defaultdict(list))
    timbre_hashes = set()
    extractor_sha256 = sha(Path(__file__).with_name('maestro_e_pair_features.py'))
    for excerpt, variants in grouped.items():
        control, altered = sorted(variants, key=lambda r:r['condition'])
        assert control['condition'] == 'clean' and altered['condition'] == 'edited'
        work = control['work_id']
        split = control['split']
        assert split == altered['split'] and work == altered['work_id']
        by_work[work].append(float(control['excerpt_start_s']))
        assert altered['excerpt_start_s'] == control['excerpt_start_s'] and control['duration_s'] == altered['duration_s']
        src = PROJECT / 'data/maestro_e' / work
        upstream = json.loads((src / 'provenance.json').read_text())
        expected_score = sha(src / 'score.mid')
        assert upstream['sample_id'] == work and upstream['revision'] == control['revision']
        assert upstream['files']['score.mid']['sha256'] == expected_score
        raw_control = RAW / control['sample_id']
        score_hash = sha(raw_control/'score.mid')
        original = {e['id']:e for e in json.loads((raw_control/'render_notes.json').read_text())}
        ref = {n.id:n for n in load_midi(raw_control/'score.mid', annotate=False)}
        assert original.keys() == ref.keys()
        assert all(e['pitch'] == ref[k].pitch for k,e in original.items())
        for row in variants:
            sid = row['sample_id']
            folder = RAW/sid
            truth = json.loads((folder/'truth.json').read_text())
            trans = json.loads((folder/'transkun.json').read_text())
            rendered = {x['id']:x for x in json.loads((folder/'render_notes.json').read_text())}
            assert truth['sample_id'] == sid and truth['work_id'] == work and truth['condition'] == row['condition']
            assert truth['upstream_score_sha256'] == expected_score
            assert truth['render_notes_sha256'] == sha(folder/'render_notes.json')
            assert truth['score_sha256'] == score_hash == sha(folder/'score.mid')
            timbre_hashes.add(truth['soundfont_sha256'])
            wav_hash = sha(folder/'performance.wav')
            midi_hash = sha(folder/'transkun.mid')
            assert truth['wav_sha256'] == wav_hash == trans['input_sha256']
            assert trans['input'] == 'performance.wav' and trans['midi_sha256'] == midi_hash
            assert trans['cuda'] and trans['transkun'] == '2.0.1'
            assert abs(trans['duration_seconds']-float(row['duration_s'])) < 1/RATE
            assert trans['piano_notes'] == len(load_midi(folder/'transkun.mid', annotate=False))
            with np.load(FEATURES/(sid+'.npz'), allow_pickle=False) as features:
                assert features['sample_id'].item() == sid
                assert features['wav_sha256'].item() == wav_hash and features['transcription_sha256'].item() == midi_hash
                assert features['score_sha256'].item() == score_hash
                assert features['extractor_sha256'].item() == extractor_sha256
                assert not set(features.files) & {'truth','target','pairs','extras','missing','render_notes'}
            score = summary[split]
            score['clips'] += 1
            score[row['condition'] + '_seconds'] += trans['duration_seconds']
            expected = {k:dict(v) for k,v in original.items()}
            for key in ('pairs','extras','missing'):
                assert len(truth[key]) == (N_EDITS if row['condition'] == 'edited' else 0)
                score[key] += len(truth[key])
            positive_lags = []
            negative_lags = []
            for p in truth['pairs'] + truth['missing']:
                identity = p['ref_id']
                source = ref[identity]
                baseline = original[identity]
                assert p['ref_time'] == source.onset and p['expected_pitch'] == source.pitch == p['ref_pitch']
                assert p['original_onset'] == baseline['start']/RATE
                if 'played_pitch' not in p:
                    assert p['played_time'] == baseline['start']/RATE
                    del expected[identity]
                    continue
                actual = rendered[identity]
                lag = actual['start'] - baseline['start']
                assert actual['pitch'] == p['played_pitch'] and p['played_time'] == actual['start']/RATE
                assert lag == p['offset_frames'] and .016*RATE <= abs(lag) <= .18*RATE
                expected[identity] = dict(shifted(baseline, actual['start']), pitch=p['played_pitch'])
                positive_lags.append(lag)
                gap_values[split]['pair'].append(abs(source.pitch - p['played_pitch']))
            removed = {p['ref_id'] for p in truth['missing']}
            for e in truth['extras']:
                marker = e['played_id']
                anchor = original[e['anchor_ref_id']]
                other = original[e['omitted_ref_id']]
                actual = rendered[marker]
                assert e['omitted_ref_id'] in removed and anchor['id'] in rendered
                assert rendered[anchor['id']] == anchor
                assert actual['start']/RATE == e['played_time'] and actual['pitch'] == e['played_pitch']
                assert abs(actual['start']-anchor['start']) <= .045*RATE + .5
                lag = actual['start']-other['start']
                assert lag == e['offset_frames'] and .016*RATE <= abs(lag) <= .18*RATE
                expected[marker] = dict(shifted(anchor, actual['start']), pitch=actual['pitch'], id=marker)
                negative_lags.append(lag)
                gap_values[split]['independent'].append(abs(other['pitch'] - e['played_pitch']))
            assert expected == rendered and sorted(positive_lags) == sorted(negative_lags)
            offset_values[split].extend(positive_lags)
    assert len(grouped) == 62 and len(timbre_hashes) == 1
    for row in works:
        starts = sorted(by_work[row['sample_id']])
        if row['split'] == 'train':
            assert len(starts) == 2 and starts[1]-starts[0] >= 26
        else:
            assert len(starts) == 1
    for part, stats in summary.items():
        stats['works'] = sum(r['split'] == part for r in works)
        signed = np.asarray(offset_values[part]) * 1000 / RATE
        stats['signed_ms_range_both_classes'] = [round(float(signed.min()), 3), round(float(signed.max()), 3)]
        stats['absolute_ms_median_both_classes'] = round(float(np.median(abs(signed))), 3)
        stats['early_edits_per_class'] = int((signed < 0).sum())
        stats['pitch_gap_distributions'] = {k:dict(sorted(Counter(gaps).items())) for k,gaps in gap_values[part].items()}
        assert all(1 <= gap <= 7 for gaps in gap_values[part].values() for gap in gaps)
    settings = ('transkun','torch','device','cuda_visible_devices','checkpoint_sha256','config_sha256')
    report = dict(manifest_sha256=sha(manifest), seed=SEED, rate=RATE, renderer='tinysoundfont',
                  renderer_version=truth['renderer_version'], soundfont_sha256=next(iter(timbre_hashes)),
                  transcriber={k:trans[k] for k in settings}, splits={k:dict(v) for k,v in summary.items()})
    (RESULTS / 'data_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Audited', len(rows), 'waveforms, GPU transcriptions, edit logs and model inputs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'audit'))
    args = parser.parse_args()
    if args.command == 'generate':
        generate()
    else:
        audit()
