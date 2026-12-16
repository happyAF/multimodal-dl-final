"""Count complete expected→played note substitutions against known edit identities."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


EVENT_KEYS = ('ref_id', 'expected_pitch', 'played_pitch', 'played_time')
TOLERANCE = 0.05


def read_truth(path):
    """Read all annotated substitutions for a recording, including ones absent from DTW."""
    return json.loads(Path(path).read_text(encoding='utf-8'))['pairs']


def _event_key(ref_id, expected, played, when):
    if not isinstance(ref_id, str) or not ref_id or expected != int(expected) or played != int(played):
        raise ValueError('Missing score identity or non-integer pitch')
    if expected == played or not (0 <= expected <= 127 and 0 <= played <= 127) or not np.isfinite(when):
        raise ValueError('A substitution requires distinct MIDI pitches and a finite performed onset')
    return (str(ref_id), int(expected), int(played))


def match_targets(candidates, truth):
    """Return one target per candidate, maximizing full pairs then minimizing onset distance."""
    fields = [np.asarray(candidates[k]) for k in EVENT_KEYS]
    if any(field.shape != (len(fields[0]),) for field in fields):
        raise ValueError('Provide one score identity, two pitches and a performed onset per candidate')
    gold = defaultdict(list)
    for row in truth:
        key = _event_key(row['ref_id'], row.get('expected_pitch', row.get('ref_pitch')),
                         row['played_pitch'], row['played_time'])
        gold[key].append(float(row['played_time']))
    pred = defaultdict(list)
    for i, values in enumerate(zip(*fields, strict=True)):
        pred[_event_key(*values)].append(i)
    targets = np.zeros(len(fields[0]), dtype=np.uint8)
    for key, rows in pred.items():
        if key not in gold:
            continue
        indices = np.asarray(rows)
        onsets = fields[-1][indices, None]
        actual = np.asarray(gold[key])[None, :]
        distance = np.abs(onsets - actual)
        valid = (onsets - TOLERANCE <= actual) & (actual <= onsets + TOLERANCE)
        penalty = 1 + TOLERANCE * min(distance.shape)
        i, j = linear_sum_assignment(np.where(valid, distance, penalty))
        targets[indices[i[valid[i, j]]]] = 1
    return targets


def summarize(tp, fp, fn):
    tp, fp, fn = int(tp), int(fp), int(fn)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def prepare_counts(samples, predictions):
    """Precompute each event's match when DTW produced at most one candidate per score note."""
    if not samples or samples.keys() != predictions.keys():
        raise ValueError('A score vector is required for every recording')
    clips = {}
    for sid, song in samples.items():
        candidates = song['candidates']
        p = np.asarray(predictions[sid], dtype=np.float64)
        if p.shape != np.shape(candidates['ref_id']) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f'Invalid candidate scores for {sid}')
        # The production matcher assigns each reference note at most once. Under this invariant
        # filtering another candidate cannot change whether this score ID matches the truth.
        if len(set(candidates['ref_id'])) != len(p):
            raise ValueError(f'DTW proposed multiple substitutions for one score ID in {sid}')
        y = match_targets(candidates, song['truth'])
        clips[sid] = dict(prob=p, target=y, gold=len(song['truth']), condition=song['condition'],
                          work_id=song['work_id'], duration_s=song['duration_s'])
    return clips


def _counts(clip, threshold):
    retained = clip['prob'] >= threshold
    tp = int(clip['target'][retained].sum())
    return np.array([tp, int(retained.sum()) - tp, clip['gold'] - tp], dtype=np.int64)


def select_threshold(clips):
    original = sum(int(c['target'].sum()) for c in clips.values())
    if not original:
        return 0.
    best_key, cutoff = None, 0.
    for step in range(101):
        threshold = step / 100
        tp, fp, fn = np.sum([_counts(c, threshold) for c in clips.values()], axis=0)
        if tp * 100 < 95 * original:
            continue
        key = (2 * tp / (2 * tp + fp + fn), tp, -fp, -threshold)
        if best_key is None or key > best_key:
            best_key, cutoff = key, threshold
    return cutoff


def evaluate(clips, threshold):
    from sklearn.metrics import average_precision_score

    if not 0 <= threshold <= 1:
        raise ValueError('Invalid probability threshold')
    by_work = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    by_condition = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    seconds = defaultdict(float)
    per_clip = {}
    for sid, c in clips.items():
        counts = _counts(c, threshold)
        by_work[c['work_id']] += counts
        by_condition[c['condition']] += counts
        seconds[c['condition']] += c['duration_s']
        per_clip[sid] = summarize(*counts)
    total = summarize(*np.sum(list(by_work.values()), axis=0))
    y = np.concatenate([c['target'] for c in clips.values()])
    probs = np.concatenate([c['prob'] for c in clips.values()])
    base_tp = int(y.sum())
    total['rule_tp_retention'] = total['tp'] / base_tp if base_tp else None
    total['candidate_ap'] = float(average_precision_score(y, probs)) if base_tp else None
    control = {k: dict(**summarize(*counts), seconds=seconds[k], fp_per_min=float(counts[1]) * 60 / seconds[k])
               for k, counts in by_condition.items()}
    return {'all': total, 'conditions': control, 'per_work': {k: summarize(*v) for k, v in by_work.items()},
            'per_clip': per_clip}


def work_interval(rule, joint):
    """Paired percentile bootstrap of the difference in pooled F1, resampling whole works."""
    if rule['per_work'].keys() != joint['per_work'].keys():
        raise ValueError('Compare the same held-out works')
    works = sorted(rule['per_work'])
    draw = np.random.default_rng(241).integers(len(works), size=(2000, len(works)))
    scores = []
    for result in (rule, joint):
        counts = np.array([[result['per_work'][w][k] for k in ('tp', 'fp', 'fn')] for w in works])
        tp, fp, fn = counts[draw].sum(axis=1).T
        den = 2 * tp + fp + fn
        scores.append(np.divide(2 * tp, den, out=np.full(len(tp), np.nan), where=den > 0))
    delta = scores[1] - scores[0]
    if not np.isfinite(delta).any():
        return [None, None]
    return np.nanquantile(delta, [.025, .975]).tolist()


def independent_pairs(samples, clips, threshold):
    """Count false pairs joining deliberately separate deletions and additions in edited clips."""
    count = 0
    for sid, sample in samples.items():
        if sample['condition'] != 'edited':
            continue
        removed = {e['ref_id'] for e in sample['independent_missing']}
        inserted = sample['independent_extra']
        c = sample['candidates']
        false = (clips[sid]['prob'] >= threshold) & (clips[sid]['target'] == 0)
        for i in np.flatnonzero(false):
            if c['ref_id'][i] in removed and any(
                c['played_pitch'][i] == e['played_pitch'] and
                c['played_time'][i] - TOLERANCE <= e['played_time'] <= c['played_time'][i] + TOLERANCE
                for e in inserted
            ):
                count += 1
    return count


def run(action):
    import csv
    import os
    import torch
    from experiments.maestro_e_concordance_eval import digest, write_json
    from experiments.maestro_e_pair_model import MODES, RESULTS, OUTPUTS, load_model, predict

    if not torch.cuda.is_available():
        raise RuntimeError('Pair scoring requires CUDA')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    manifest = RESULTS / 'manifest.csv'
    with manifest.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    all_clips = {r['sample_id'] for r in rows}
    variants = {(r['work_id'], r['split'], r['condition']) for r in rows}
    work_splits = {(r['work_id'], r['split']) for r in rows}
    if (len(rows) != len(all_clips) or len(variants) != len(rows) or len(variants) != 2 * len(work_splits)
            or {r['condition'] for r in rows} != {'clean', 'edited'}
            or len(work_splits) != len({r['work_id'] for r in rows})):
        raise ValueError('Each work must have one clean and one edited recording, both in one split')
    paths = {mode: OUTPUTS / 'maestro_e_pair_models' / f'{mode}.pt' for mode in MODES}
    signature = {'manifest_sha256': digest(manifest), 'protocol_sha256': digest(RESULTS / 'protocol.md'),
                 'checkpoint_sha256': {key: digest(path) for key, path in paths.items()},
                 'code_sha256': {name: digest(Path(__file__).with_name(name + '.py')) for name in (
                     'maestro_e_pair_eval', 'maestro_e_pair_features', 'maestro_e_pair_model')}}
    calibrating = action == 'calibrate'
    calibration = RESULTS / 'calibration.json'
    thresholds = {'rule': 0.}
    if not calibrating:
        frozen = json.loads(calibration.read_text(encoding='utf-8'))
        if frozen['signature'] != signature or frozen['split'] != 'validation':
            raise ValueError('Weights, scoring code or data manifest differ from the frozen validation run')
        thresholds = frozen['thresholds']
    split = 'validation' if calibrating else 'test'
    samples, sources = {}, {}
    for row in rows:
        if row['split'] != split:
            continue
        sid = row['sample_id']
        label = OUTPUTS / 'maestro_e_pairs_data' / sid / 'truth.json'
        archive = OUTPUTS / 'maestro_e_pair_features' / f'{sid}.npz'
        with np.load(archive, allow_pickle=False) as data:
            if data['sample_id'].item() != sid:
                raise ValueError(f'Unexpected recording identity for {sid}')
            inputs = {k: data[k] for k in (*EVENT_KEYS, 'audio', 'score', 'meta', 'meta_names')}
            seconds = float(data['duration_seconds'])
        interventions = json.loads(label.read_text(encoding='utf-8'))
        truth = interventions['pairs']
        if seconds <= 0 or (row['condition'] == 'clean' and truth):
            raise ValueError(f'Invalid exposure or control labels in {sid}')
        samples[sid] = dict(work_id=row['work_id'], condition=row['condition'], duration_s=seconds,
                            candidates=inputs, truth=truth, independent_missing=interventions['missing'],
                            independent_extra=interventions['extras'])
        sources[sid] = {'input_sha256': digest(archive), 'truth_sha256': digest(label)}
    results = {}
    for mode in ('rule', *MODES):
        if mode == 'rule':
            probs = {sid: np.ones(len(s['candidates']['ref_id'])) for sid, s in samples.items()}
        else:
            model = load_model(paths[mode])
            probs = {sid: predict(model, s['candidates']) for sid, s in samples.items()}
        clips = prepare_counts(samples, probs)
        if calibrating and mode != 'rule':
            thresholds[mode] = select_threshold(clips)
        results[mode] = evaluate(clips, thresholds[mode])
        results[mode]['independent_edits_joined'] = independent_pairs(samples, clips, thresholds[mode])
    report = {'split': split, 'thresholds': thresholds, 'signature': signature, 'clip_hashes': sources,
              'device': torch.cuda.get_device_name(), 'models': results}
    if not calibrating:
        report.update(calibration_sha256=digest(calibration),
                      joint_minus_rule_f1_95pct=work_interval(results['rule'], results['joint']))
    destination = calibration if calibrating else RESULTS / 'test.json'
    write_json(destination, report)
    print(destination, thresholds, flush=True)
    print('rule', results['rule']['all'], 'joint', results['joint']['all'], flush=True)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('calibrate', 'test'))
    run(parser.parse_args().action)
