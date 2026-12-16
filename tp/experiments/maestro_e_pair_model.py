"""Train a binary verifier of the complete expected→played pitch pair on GPU."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


RESULTS = Path('experiments/results/maestro_e_pairs')
OUTPUTS = Path('experiments/outputs')
MODES = ('metadata', 'metadata_audio', 'metadata_score', 'joint')
SEED = 61


def patch_encoder():
    return nn.Sequential(nn.Conv2d(2, 8, 5, stride=2, padding=2), nn.SiLU(),
                         nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.SiLU(),
                         nn.AvgPool2d(3, stride=2), nn.Flatten(), nn.Linear(72, 16), nn.SiLU())


class PairVerifier(nn.Module):
    def __init__(self, mode, meta_names):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'Unknown mode {mode}')
        self.mode, self.meta_names = mode, tuple(meta_names)
        self.velocity_column = self.meta_names.index('expected_velocity')
        dim = len(meta_names)
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('scale', torch.ones(dim))
        self.context = nn.Sequential(nn.Linear(dim, 16), nn.SiLU())
        self.acoustic = patch_encoder() if mode in ('metadata_audio', 'joint') else None
        self.symbolic = patch_encoder() if mode in ('metadata_score', 'joint') else None
        branches = 1 + int(self.acoustic is not None) + int(self.symbolic is not None) + int(mode == 'joint')
        self.head = nn.Sequential(nn.Linear(16 * branches, 24), nn.SiLU(), nn.Dropout(.15), nn.Linear(24, 1))

    def forward(self, audio, score, meta):
        normalized = (meta - self.mean) / self.scale
        # MusicXML may omit note velocity. Its zero sentinel denotes an unknown dynamic.
        velocity = self.velocity_column
        normalized[:, velocity] = normalized[:, velocity].masked_fill(meta[:, velocity] == 0, 0.)
        parts = [self.context(normalized)]
        if self.acoustic is not None:
            sound = self.acoustic(audio)
            parts.append(sound)
        if self.symbolic is not None:
            notation = self.symbolic(score)
            parts.append(notation)
        if self.mode == 'joint':
            parts.append(sound * notation)
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


def load_model(path, device='cuda'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = PairVerifier(saved['mode'], saved['meta_names'])
    model.load_state_dict(saved['state_dict'])
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, arrays):
    if tuple(arrays['meta_names']) != model.meta_names:
        raise ValueError('Pair metadata fields differ from the training schema.')
    model.eval()
    chunks = []
    for start in range(0, len(arrays['meta']), 256):
        rows = slice(start, start + 256)
        inputs = [torch.as_tensor(arrays[key][rows], dtype=torch.float32, device=model.mean.device)
                  for key in ('audio', 'score', 'meta')]
        chunks.append(model(*inputs).sigmoid().cpu().numpy())
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def training_weights(work_ids, targets):
    """Equal total weight per work, then equal weight per represented class within it."""
    weights = np.zeros(len(targets), dtype=np.float64)
    for work in np.unique(work_ids):
        idx = np.flatnonzero(work_ids == work)
        y = targets[idx].astype(int)
        counts = np.bincount(y, minlength=2)
        weights[idx] = 1. / (counts[y] * np.count_nonzero(counts))
    return weights / weights.mean()


def load_split(rows, split, features, raw):
    from experiments.maestro_e_pair_eval import match_targets, read_truth

    inputs = defaultdict(list)
    works, targets = [], []
    meta_names = None
    for row in rows:
        if row['split'] != split:
            continue
        sid = row['sample_id']
        with np.load(features / f'{sid}.npz', allow_pickle=False) as song:
            if song['sample_id'].item() != sid:
                raise ValueError(f'Inconsistent sample ID for {sid}')
            names = tuple(song['meta_names'].tolist())
            if meta_names is not None and names != meta_names:
                raise ValueError(f'Metadata field mismatch in {sid}')
            meta_names = names
            target = match_targets(song, read_truth(raw / sid / 'truth.json'))
            for field in ('audio', 'score', 'meta'):
                inputs[field].append(song[field])
            targets.extend(target)
            works.extend([row['work_id']] * len(target))
    if not targets or len(set(targets)) != 2:
        raise ValueError(f'Need positive and negative candidates in {split}')
    y = np.array(targets, dtype=np.float32)
    work_id = np.array(works)
    weights = training_weights(work_id, y)
    arrays = [np.concatenate(values) for values in inputs.values()] + [y, weights]
    return [torch.as_tensor(a, dtype=torch.float32, device='cuda') for a in arrays], meta_names


def fit(mode, names, train, dev, epochs, dest, model_class=PairVerifier):
    torch.manual_seed(SEED)
    model = model_class(mode, names).to(train[0].device)
    model.mean.copy_(train[2].mean(dim=0))
    model.scale.copy_(train[2].std(dim=0, unbiased=False).clamp_min(.03))
    velocity = train[2][:, model.velocity_column]
    observed = velocity[velocity > 0]
    if len(observed):
        model.mean[model.velocity_column] = observed.mean()
        model.scale[model.velocity_column] = observed.std(unbiased=False).clamp_min(.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.001)
    audio, score, meta, y, weights = train
    best_loss, best_epoch, best_state = float('inf'), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for index in torch.randperm(len(y), device=y.device).split(64):
            logits = model(audio[index], score[index], meta[index])
            loss = F.binary_cross_entropy_with_logits(logits, y[index], weight=weights[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            dev_loss = float(F.binary_cross_entropy_with_logits(model(*dev[:3]), dev[3], weight=dev[4]))
        if dev_loss < best_loss:
            best_epoch, best_loss = epoch, dev_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise ValueError(f'No finite loss for {mode}')
    archive = {'mode': mode, 'meta_names': list(names), 'state_dict': best_state, 'seed': SEED, 'epoch': best_epoch}
    stream = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            torch.save(archive, stream)
        os.replace(staged, dest)
    finally:
        staged.unlink(missing_ok=True)
    return dict(epoch=best_epoch, validation_balanced_bce=best_loss,
                parameters=sum(p.numel() for p in model.parameters()),
                checkpoint_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=RESULTS / 'manifest.csv')
    parser.add_argument('--raw', type=Path, default=OUTPUTS / 'maestro_e_pairs_data')
    parser.add_argument('--features', type=Path, default=OUTPUTS / 'maestro_e_pair_features')
    parser.add_argument('--checkpoints', type=Path, default=OUTPUTS / 'maestro_e_pair_models')
    parser.add_argument('--out', type=Path, default=RESULTS / 'training.json')
    parser.add_argument('--epochs', type=int, default=24)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.epochs < 1:
        parser.error('CUDA and a positive epoch count are required.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with args.manifest.open(newline='', encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
    splits = defaultdict(set)
    for row in rows:
        splits[row['work_id']].add(row['split'])
    if any(len(group) != 1 for group in splits.values()):
        raise ValueError('Overlapping works across splits.')
    train, names = load_split(rows, 'train', args.features, args.raw)
    dev, dev_names = load_split(rows, 'validation', args.features, args.raw)
    if names != dev_names:
        raise ValueError('Development inputs are incompatible with training data.')
    summary = dict(seed=SEED, device=torch.cuda.get_device_name(), epochs=args.epochs, torch=str(torch.__version__),
                   manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(), models={})
    for split, inputs in [('train', train), ('validation', dev)]:
        summary[split] = dict(pieces=sum(group == {split} for group in splits.values()),
                              positive=int(inputs[3].sum().item()), candidates=len(inputs[3]))
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        summary['models'][mode] = fit(mode, names, train, dev, args.epochs, args.checkpoints / f'{mode}.pt')
        print(mode, summary['models'][mode], flush=True)
    tmp = args.out.with_suffix('.tmp')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, args.out)


if __name__ == '__main__':
    main()
