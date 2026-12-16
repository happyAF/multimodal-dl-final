"""A timing-only baseline and descriptive timing audit on the original pair development panel."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.maestro_e_pair_eval import EVENT_KEYS, TOLERANCE, match_targets


PROJECT = Path(__file__).resolve().parents[1]
OLD_RESULTS = PROJECT / 'experiments/results/maestro_e_pairs'
RESULTS = PROJECT / 'experiments/results/maestro_e_pair_contrast'
OUTPUTS = PROJECT / 'experiments/outputs'
SCALE_SECONDS = .100


def timing_score(inputs):
    """Score proximity between the warped score note and the observed audio transcription onset."""
    expected = np.asarray(inputs['expected_time'], dtype=np.float64)
    played = np.asarray(inputs['played_time'], dtype=np.float64)
    if expected.ndim != 1 or played.shape != expected.shape or not (np.isfinite(expected).all() and np.isfinite(played).all()):
        raise ValueError('Provide a finite mapped and observed onset for each proposed pair')
    return np.exp(-np.abs(played - expected) / SCALE_SECONDS)


def distribution(times):
    gaps = np.asarray(times, dtype=np.float64) * 1000
    if not len(gaps):
        return {'count': 0}
    return {'count': len(gaps), 'median_ms': float(np.median(gaps)),
            'p10_ms': float(np.quantile(gaps, .10)), 'p90_ms': float(np.quantile(gaps, .90)),
            'within_20ms': int(np.sum(gaps <= 20)), 'within_50ms': int(np.sum(gaps <= 50)),
            'within_100ms': int(np.sum(gaps <= 100))}


def legacy_summary(rows, split):
    observed, generated = defaultdict(list), defaultdict(list)
    for row in rows:
        if row['split'] != split:
            continue
        sid = row['sample_id']
        file = OUTPUTS / 'maestro_e_pairs_data' / sid / 'truth.json'
        truth = json.loads(file.read_text(encoding='utf-8'))
        omitted = {e['ref_id']: e['played_time'] for e in truth['missing']}
        with np.load(OUTPUTS / 'maestro_e_pair_features' / (sid + '.npz'), allow_pickle=False) as data:
            ins = {key: data[key] for key in (*EVENT_KEYS, 'expected_time')}
        target = match_targets(ins, truth['pairs'])
        for i, is_pair in enumerate(target):
            measured = float(abs(ins['played_time'][i] - ins['expected_time'][i]))
            if is_pair:
                observed['true_pair'].append(measured)
                # The original generator changes the clean key without changing its onset.
                continue
            ref_id = ins['ref_id'][i]
            performed = ins['played_time'][i]
            extras = [e for e in truth['extras'] if e['played_pitch'] == ins['played_pitch'][i]
                      and performed - TOLERANCE <= e['played_time'] <= performed + TOLERANCE]
            if ref_id in omitted and extras:
                nearest = min(extras, key=lambda e: abs(e['played_time'] - performed))
                observed['independent_join'].append(measured)
                generated['independent_join'].append(abs(nearest['played_time'] - omitted[ref_id]))
            else:
                observed['other_false'].append(measured)
    names = ('true_pair', 'independent_join', 'other_false')
    return {'observed_mapped_to_transcribed_onset': {k: distribution(observed[k]) for k in names},
            'known_time_between_independent_edits': distribution(generated['independent_join'])}


def main():
    path = OLD_RESULTS / 'manifest.csv'
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    result = {'source_manifest_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'score_time_scale_seconds': SCALE_SECONDS,
              'method': 'Absolute difference between mapped expected onset and observed transcription onset. '
                        'Independent joins must match both a separately omitted reference ID and an inserted '
                        'pitch within 50 ms of its played onset. Known edit time uses the stored generator times.',
              'splits': {s: legacy_summary(rows, s) for s in ('train', 'validation')}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / 'legacy_timing.json'
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
