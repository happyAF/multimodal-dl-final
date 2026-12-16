"""Compare time pooling methods on identical splits, seeds and validation criteria."""
import json

import numpy as np
import torch
from torch import nn

from experiments.maestro_e_pair_model import PairVerifier, fit, predict, training_weights
from experiments.maestro_e_pair_contrast_model import (
    EPOCHS, FIELDS, ORIGINAL, OUTPUTS, RESULTS, load_block, read_manifest,
)
from experiments.maestro_e_pair_contrast_eval import (
    FEATURES, RAW, check_splits, count_joins, evaluate, load_samples, prepare_counts, select_threshold,
)


class TemporalVerifier(PairVerifier):
    def __init__(self, mode, names):
        super().__init__('joint', names)
        self.pool = mode
        # Preserve the seven time steps after the two convolutions.
        self.acoustic = self.acoustic[:4]
        self.frame = nn.Sequential(nn.Linear(8 * 7, 16), nn.SiLU())

    def forward(self, audio, score, meta):
        normalized = (meta - self.mean) / self.scale
        velocity = self.velocity_column
        normalized[:, velocity] = normalized[:, velocity].masked_fill(meta[:, velocity] == 0, 0.)
        notation = self.symbolic(score)
        frames = self.frame(self.acoustic(audio).transpose(1, 2).flatten(2))
        if self.pool == 'attention':
            weights = (frames * notation[:, None]).sum(-1).div(4).softmax(1)
            sound = (frames * weights.unsqueeze(-1)).sum(1)
        else:
            sound = frames.mean(1)
        return self.head(torch.cat([self.context(normalized), sound, notation, sound * notation], 1)).squeeze(-1)


def tensors(block):
    weights = training_weights(block['work'], block['y'])
    return [torch.as_tensor(a, dtype=torch.float32) for a in [*(block[k] for k in FIELDS), block['y'], weights]]


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows, old_rows = read_manifest(RESULTS), read_manifest(ORIGINAL)
    check_splits(rows, old_rows)
    old, names = load_block(old_rows, 'train', OUTPUTS / 'maestro_e_pair_features', OUTPUTS / 'maestro_e_pairs_data')
    hard, hard_names = load_block(rows, 'train', FEATURES, RAW)
    val, val_names = load_block(rows, 'validation', FEATURES, RAW)
    assert names == hard_names == val_names
    train = tensors({k: np.concatenate([old[k], hard[k]]) for k in hard})
    dev = tensors(val)
    directory = OUTPUTS / 'maestro_e_local_attention_models'
    directory.mkdir(exist_ok=True)
    report = {}
    for mode in ('joint', 'mean', 'attention'):
        cls = PairVerifier if mode == 'joint' else TemporalVerifier
        path = directory / f'{mode}.pt'
        metrics = fit(mode, names, train, dev, EPOCHS, path, model_class=cls)
        model = cls(mode, names)
        model.load_state_dict(torch.load(path, weights_only=True)['state_dict'])
        for split in ('validation', 'test'):
            songs, _ = load_samples(rows, split)
            clips = prepare_counts(songs, {s: predict(model, v['candidates']) for s, v in songs.items()})
            if split == 'validation':
                metrics['threshold'] = select_threshold(clips)
            cutoff = metrics['threshold']
            metrics[split] = {**evaluate(clips, cutoff)['all'], **count_joins(songs, clips, cutoff)}
        report[mode] = metrics
        print(mode, metrics['test']['f1'], flush=True)
    (RESULTS / 'local_attention.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
