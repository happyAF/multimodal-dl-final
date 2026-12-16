"""Replay a frozen augmented verifier on the previously studied, easier substitution panel."""

import json
import os

import torch

from experiments.maestro_e_concordance_eval import digest, write_json
from experiments.maestro_e_pair_contrast_eval import OUTPUTS, PREVIOUS, RESULTS, load_samples, read_rows
from experiments.maestro_e_pair_eval import evaluate, independent_pairs, prepare_counts
from experiments.maestro_e_pair_model import load_model, predict


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the legacy replay.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    previous = json.loads((PREVIOUS / 'test.json').read_text())
    frozen = json.loads((RESULTS / 'calibration.json').read_text())
    fresh_test = json.loads((RESULTS / 'test.json').read_text())
    checkpoint = OUTPUTS / 'maestro_e_pair_contrast_models/joint.pt'
    if (digest(checkpoint) != frozen['signature']['checkpoint_sha256']['joint'] or
            fresh_test['calibration_sha256'] != digest(RESULTS / 'calibration.json')):
        raise ValueError('Use weights and calibration from the completed hard-panel test.')
    rows = read_rows(PREVIOUS / 'manifest.csv')
    samples, hashes = load_samples(rows, 'test', raw=OUTPUTS / 'maestro_e_pairs_data',
                                   features=OUTPUTS / 'maestro_e_pair_features')
    if hashes != previous['clip_hashes'] or digest(PREVIOUS / 'manifest.csv') != previous['signature']['manifest_sha256']:
        raise ValueError('The previously reported benchmark differs from the local replay inputs.')
    model = load_model(checkpoint)
    clips = prepare_counts(samples, {sid: predict(model, song['candidates']) for sid, song in samples.items()})
    threshold = frozen['thresholds']['joint']
    current = evaluate(clips, threshold)
    current['independent_edits_joined'] = independent_pairs(samples, clips, threshold)
    methods = {'rule': previous['models']['rule'], 'previous_frozen': previous['models']['joint'], 'joint': current}
    summary = {k: dict(**v['all'], independent_edits_joined=v['independent_edits_joined'],
                       clean_fp=v['conditions']['clean']['fp']) for k, v in methods.items()}
    report = dict(panel='Previously evaluated substitution test works; secondary descriptive replay.',
                  works=len(current['per_work']), clips=len(clips), previous_test_sha256=digest(PREVIOUS / 'test.json'),
                  hard_calibration_sha256=digest(RESULTS / 'calibration.json'), joint_checkpoint_sha256=digest(checkpoint),
                  thresholds={'rule': 0., 'previous_frozen': previous['thresholds']['joint'], 'joint': threshold},
                  models=summary)
    write_json(RESULTS / 'legacy_regression.json', report)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
