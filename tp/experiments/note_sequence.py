"""Build candidate-centred, nine-event windows in aligned score order."""
import csv
from pathlib import Path

import numpy as np

RADIUS = 4
WIDTH = 2 * RADIUS + 1
FIELDS = ('has_score', 'has_played', 'score_pitch', 'played_pitch', 'score_duration',
          'played_duration', 'onset_deviation', 'relative_time')
OUTPUT = Path('experiments/outputs/note_sequences')


def windows(comparison):
    events = comparison.results
    times = comparison.time_map(np.asarray([r.ref_time for r in events]))
    features = []
    for row, time in zip(events, times):
        a, b = row.ref, row.perf
        features.append([a is not None, b is not None, (a.pitch-60)/24 if a else 0,
                         (b.pitch-60)/24 if b else 0, np.log1p(a.duration) if a else 0,
                         np.log1p(b.duration) if b else 0, (b.onset-time) if a and b else 0, 0])
    centers = [i for i,r in enumerate(events) if r.kind == 'pitch']
    seq = np.zeros((len(centers), WIDTH, len(FIELDS)), dtype=np.float32)
    links = np.full((len(centers), WIDTH, 4), -1., dtype=np.float64)
    for n, center in enumerate(centers):
        for i in range(max(0, center-RADIUS), min(len(events), center+RADIUS+1)):
            slot = i - center + RADIUS
            row = events[i]
            seq[n, slot] = features[i]
            seq[n, slot, -1] = times[i] - times[center]
            if row.ref:
                links[n,slot,:2] = row.ref.pitch, times[i]
            if row.perf:
                links[n,slot,2:] = row.perf.pitch, row.perf.onset
    return seq, links


def main():
    from src.compare import compare
    from src.events import load_midi
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for panel, feature_dir in [('maestro_e_pairs', 'maestro_e_pair_features'),
                               ('maestro_e_pair_contrast', 'maestro_e_pair_contrast_features')]:
        with Path('experiments/results', panel, 'manifest.csv').open() as stream:
            for row in csv.DictReader(stream):
                if panel == 'maestro_e_pairs' and row['split'] != 'train':
                    continue
                sid = row['sample_id']
                raw = OUTPUT.parent / (panel + '_data') / sid
                aligned = compare(load_midi(raw/'score.mid', annotate=False), load_midi(raw/'transkun.mid', annotate=False))
                seq, links = windows(aligned)
                candidates = [r for r in aligned.results if r.kind == 'pitch']
                with np.load(OUTPUT.parent/feature_dir/(sid+'.npz')) as archive:
                    np.testing.assert_array_equal([r.ref.id for r in candidates], archive['ref_id'])
                    np.testing.assert_array_equal(links[:,RADIUS,2], archive['played_pitch'])
                    np.testing.assert_allclose(links[:,RADIUS,3], archive['played_time'])
                np.save(OUTPUT/(sid+'.npy'), seq)
        print(panel, flush=True)


if __name__ == '__main__':
    main()
