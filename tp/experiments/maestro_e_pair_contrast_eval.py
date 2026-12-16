"""Freeze thresholds on hard validation examples and score independent false joins on new works."""

import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from experiments.maestro_e_concordance_eval import digest, write_json
from experiments.maestro_e_pair_eval import (
    EVENT_KEYS, TOLERANCE, evaluate, prepare_counts, select_threshold, work_interval,
)


OUTPUTS = Path('experiments/outputs')
RESULTS = Path('experiments/results/maestro_e_pair_contrast')
PREVIOUS = RESULTS.parent / 'maestro_e_pairs'
FEATURES = OUTPUTS / 'maestro_e_pair_contrast_features'
RAW = OUTPUTS / 'maestro_e_pair_contrast_data'
NEW_MODES = ('old_only_joint', 'metadata', 'metadata_audio', 'metadata_score', 'joint')
GAP_BANDS = ('under_50ms', '50_to_under_100ms', '100ms_or_more')


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def check_splits(rows, previous_rows):
    works = defaultdict(set)
    for r in rows:
        works[r['split']].add(r['work_id'])
    if {s: len(w) for s, w in works.items()} != {'train': 24, 'validation': 6, 'test': 8}:
        raise ValueError('Expected 24 training, 6 validation and 8 new test works')
    if (len({r['sample_id'] for r in rows}) != len(rows)
            or sum(map(len, works.values())) != len(set.union(*works.values()))
            or works['test'] & {r['work_id'] for r in previous_rows}):
        raise ValueError('Found overlapping clips or works across reserved samples')
    paired = defaultdict(list)
    for row in rows:
        paired[row['work_id'], row['excerpt_id']].append(row['condition'])
    if any(sorted(v) != ['clean', 'edited'] for v in paired.values()):
        raise ValueError('Every selected excerpt needs matched edited and clean conditions')


def load_samples(rows, split, raw=RAW, features=FEATURES):
    samples, hashes = {}, {}
    for row in rows:
        if row['split'] != split:
            continue
        sid = row['sample_id']
        label = raw / sid / 'truth.json'
        source = features / f'{sid}.npz'
        truth = json.loads(label.read_text(encoding='utf-8'))
        if truth['work_id'] != row['work_id'] or truth['condition'] != row['condition'] or truth['sample_id'] != sid:
            raise ValueError(f'Unexpected truth identity for {sid}')
        with np.load(source, allow_pickle=False) as data:
            if (str(data['sample_id']) != sid or str(data['wav_sha256']) != truth['wav_sha256']
                    or str(data['score_sha256']) != truth['score_sha256']):
                raise ValueError(f'Feature and truth sources differ for {sid}')
            arrays = {k: data[k] for k in (*EVENT_KEYS, 'expected_time', 'meta', 'meta_names', 'audio', 'score')}
            duration = float(data['duration_seconds'])
        if duration <= 0 or (row['condition'] == 'clean' and any(truth[k] for k in ('pairs', 'extras', 'missing'))):
            raise ValueError(f'Invalid duration or control in {sid}')
        samples[sid] = dict(candidates=arrays, truth=truth['pairs'], independent_missing=truth['missing'],
                            independent_extra=truth['extras'], work_id=row['work_id'], condition=row['condition'],
                            duration_s=duration)
        hashes[sid] = {'truth_sha256': digest(label), 'input_sha256': digest(source)}
    return samples, hashes


def independent_mask(song, target):
    """Both the score-note identity and the separately added, transcribed note must match."""
    fields = song['candidates']
    removed = {e['ref_id'] for e in song['independent_missing']}
    additions = defaultdict(list)
    for e in song['independent_extra']:
        additions[e['played_pitch']].append(e['played_time'])
    mask = np.zeros(len(target), dtype=bool)
    for i in np.flatnonzero(target == 0):
        if fields['ref_id'][i] in removed:
            pitch, onset = fields['played_pitch'][i], fields['played_time'][i]
            mask[i] = any(onset - TOLERANCE <= t <= onset + TOLERANCE for t in additions[pitch])
    return mask


def count_joins(samples, clips, threshold):
    bands = {name: {'true_pairs_proposed': 0, 'true_pairs_kept': 0, 'false_joins_proposed': 0,
                    'false_joins_kept': 0} for name in GAP_BANDS}
    per_work = defaultdict(int)
    for sid, c in clips.items():
        song = samples[sid]
        independent = independent_mask(song, c['target'])
        kept = c['prob'] >= threshold
        true = c['target'].astype(bool)
        per_work[song['work_id']] += int((kept & independent).sum())
        p = song['candidates']
        gap = np.abs(p['expected_time'] - p['played_time'])
        indices = np.searchsorted([.05, .1], gap, side='right')
        for i, key in enumerate(GAP_BANDS):
            in_band = indices == i
            groups = {'true_pairs_proposed': true, 'true_pairs_kept': true & kept,
                      'false_joins_proposed': independent, 'false_joins_kept': independent & kept}
            for field, values in groups.items():
                bands[key][field] += int(np.sum(in_band & values))
    return {'independent_edits_joined': sum(per_work.values()), 'independent_joins_by_work': dict(per_work),
            'timing_gap_bands': bands}


def run(action):
    import torch
    from experiments.maestro_e_pair_model import load_model, predict
    from experiments.maestro_e_pair_timing import timing_score

    if not torch.cuda.is_available():
        raise RuntimeError('GPU inference is required for this experiment')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    manifest = RESULTS / 'manifest.csv'
    rows = read_rows(manifest)
    check_splits(rows, read_rows(PREVIOUS / 'manifest.csv'))
    old_calibration = PREVIOUS / 'calibration.json'
    previous = json.loads(old_calibration.read_text(encoding='utf-8'))
    old_path = OUTPUTS / 'maestro_e_pair_models/joint.pt'
    new = {k: OUTPUTS / 'maestro_e_pair_contrast_models' / f'{k}.pt' for k in NEW_MODES}
    if previous['signature']['checkpoint_sha256']['joint'] != digest(old_path):
        raise ValueError('Original model and its original thresholds have drifted apart')
    training_file = RESULTS / 'training.json'
    training = json.loads(training_file.read_text(encoding='utf-8'))
    model_hashes = {k: digest(path) for k, path in new.items()}
    if (training['manifest_sha256'] != digest(manifest) or
            any(training['models'][key]['checkpoint_sha256'] != sha for key, sha in model_hashes.items())):
        raise ValueError('Augmented model or manifest differs from the completed training run')
    modules = ('maestro_e_pair_eval', 'maestro_e_pair_features', 'maestro_e_pair_model',
               'maestro_e_pair_timing', 'maestro_e_pair_contrast_eval')
    signature = {'manifest_sha256': digest(manifest), 'protocol_sha256': digest(RESULTS / 'protocol.md'),
                 'previous_calibration_sha256': digest(old_calibration), 'previous_checkpoint_sha256': digest(old_path),
                 'checkpoint_sha256': model_hashes, 'training_sha256': digest(training_file),
                 'code_sha256': {m: digest(Path(__file__).with_name(m + '.py')) for m in modules}}
    calibration = RESULTS / 'calibration.json'
    calibrating = action == 'calibrate'
    split = 'validation' if calibrating else 'test'
    thresholds = {'rule': 0., 'previous_frozen': previous['thresholds']['joint']}
    if not calibrating:
        frozen = json.loads(calibration.read_text(encoding='utf-8'))
        if frozen['signature'] != signature or frozen['split'] != 'validation':
            raise ValueError('Frozen identities differ from the requested test configuration')
        thresholds = frozen['thresholds']
    samples, hashes = load_samples(rows, split)
    probabilities = {'rule': {s: np.ones(len(v['candidates']['ref_id'])) for s, v in samples.items()},
                     'timing': {s: timing_score(v['candidates']) for s, v in samples.items()}}
    for name, path in {'previous_frozen': old_path, **new}.items():
        model = load_model(path)
        probabilities[name] = {s: predict(model, v['candidates']) for s, v in samples.items()}
    probabilities['previous_recalibrated'] = probabilities['previous_frozen']
    results = {}
    for mode, probs in probabilities.items():
        clips = prepare_counts(samples, probs)
        if calibrating and mode not in thresholds:
            thresholds[mode] = select_threshold(clips)
        results[mode] = evaluate(clips, thresholds[mode])
        results[mode].update(count_joins(samples, clips, thresholds[mode]))
    report = dict(split=split, device=torch.cuda.get_device_name(), signature=signature, clip_hashes=hashes,
                  thresholds=thresholds, models=results)
    if not calibrating:
        report['calibration_sha256'] = digest(calibration)
        report['joint_f1_difference_95pct'] = {k: work_interval(results[k], results['joint'])
                                               for k in ('rule', 'old_only_joint')}
    destination = calibration if calibrating else RESULTS / 'test.json'
    write_json(destination, report)
    print(destination, thresholds, flush=True)
    print('joint', results['joint']['all'], 'independent false joins', results['joint']['independent_edits_joined'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('calibrate', 'test'))
    run(parser.parse_args().action)
