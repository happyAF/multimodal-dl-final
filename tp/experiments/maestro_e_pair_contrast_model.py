"""Train the unchanged pair verifier with additional, deliberately confusable edit pairs."""

from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from experiments.maestro_e_pair_eval import match_targets, read_truth
from experiments.maestro_e_pair_model import MODES, OUTPUTS, RESULTS as ORIGINAL, SEED, fit, training_weights


RESULTS = ORIGINAL.parent / 'maestro_e_pair_contrast'
CHECKPOINTS = OUTPUTS / 'maestro_e_pair_contrast_models'
EPOCHS = 24
FIELDS = ('audio', 'score', 'meta')


def read_manifest(directory):
    with (directory / 'manifest.csv').open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def load_block(rows, split, features, raw):
    """Read only the selected training or validation archive and its source edit labels."""
    if split not in ('train', 'validation'):
        raise ValueError('The trainer accepts training and validation splits only.')
    blocks = defaultdict(list)
    names = None
    for row in rows:
        if row['split'] != split:
            continue
        sample = row['sample_id']
        with np.load(features / f'{sample}.npz', allow_pickle=False) as archive:
            fields = tuple(archive['meta_names'].tolist())
            if archive['sample_id'].item() != sample or (names is not None and names != fields):
                raise ValueError(f'Invalid id or metadata schema in {sample}')
            names = fields
            y = match_targets(archive, read_truth(raw / sample / 'truth.json'))
            blocks['y'].append(y.astype(np.float32))
            blocks['work'].append(np.repeat(row['work_id'], len(y)))
            for key in FIELDS:
                blocks[key].append(archive[key])
    if not names:
        raise ValueError(f'No {split} clips')
    block = {key: np.concatenate(values) for key, values in blocks.items()}
    if len(np.unique(block['y'])) != 2:
        raise ValueError(f'No two-class candidate set in {split}')
    return block, names


def old_control_indices(n_original, n_additional):
    """Match augmented training length with complete repeats and one sampled remainder."""
    if n_original < 1 or n_additional < 0:
        raise ValueError('Expected a nonempty original training pool.')
    complete, extra = divmod(n_original + n_additional, n_original)
    return np.concatenate((np.tile(np.arange(n_original), complete),
                           np.random.default_rng(SEED).permutation(n_original)[:extra]))


def gpu_inputs(block):
    weight = training_weights(block['work'], block['y'])
    return [torch.as_tensor(a, dtype=torch.float32, device='cuda')
            for a in [*(block[key] for key in FIELDS), block['y'], weight]]


def counts(block):
    return dict(works=len(np.unique(block['work'])), candidates=len(block['y']), positive=int(block['y'].sum()),
                negative=int(len(block['y']) - block['y'].sum()))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Pair contrast training requires a CUDA device.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    old_rows, new_rows = read_manifest(ORIGINAL), read_manifest(RESULTS)
    splits = defaultdict(set)
    for row in (*old_rows, *new_rows):
        splits[row['work_id']].add(row['split'])
    if any(len(s) != 1 for s in splits.values()):
        raise ValueError('A work appears in multiple splits across the two manifests.')

    old, names = load_block(old_rows, 'train', OUTPUTS / 'maestro_e_pair_features', OUTPUTS / 'maestro_e_pairs_data')
    raw = OUTPUTS / 'maestro_e_pair_contrast_data'
    features = OUTPUTS / 'maestro_e_pair_contrast_features'
    hard, hard_names = load_block(new_rows, 'train', features, raw)
    val, val_names = load_block(new_rows, 'validation', features, raw)
    if hard_names != names or val_names != names:
        raise ValueError('Evaluation and training input fields must match.')
    idx = old_control_indices(len(old['y']), len(hard['y']))
    control = {key: arr[idx] for key, arr in old.items()}
    combined = {key: np.concatenate((old[key], hard[key])) for key in old}
    dev = gpu_inputs(val)
    control_tensors, augmented_tensors = gpu_inputs(control), gpu_inputs(combined)
    summary = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), seed=SEED, epochs=EPOCHS,
                   batch_size=64, steps_per_epoch=math.ceil(len(idx) / 64), validation='new hard validation only',
                   train_original=counts(old), train_new=counts(hard), train_augmented=counts(combined),
                   train_old_control=counts(control), validation_counts=counts(val), models={},
                   original_manifest_sha256=hashlib.sha256((ORIGINAL / 'manifest.csv').read_bytes()).hexdigest(),
                   manifest_sha256=hashlib.sha256((RESULTS / 'manifest.csv').read_bytes()).hexdigest())
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    for key in ('old_only_joint', *MODES):
        train, mode = (control_tensors, 'joint') if key == 'old_only_joint' else (augmented_tensors, key)
        info = fit(mode, names, train, dev, EPOCHS, CHECKPOINTS / f'{key}.pt')
        summary['models'][key] = info
        print(key, info, flush=True)
    output = RESULTS / 'training.json'
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, output)


if __name__ == '__main__':
    main()
