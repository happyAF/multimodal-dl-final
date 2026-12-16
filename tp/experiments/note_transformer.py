"""Train a single encoder layer and a uniform-pooling control on the same windows."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.maestro_e_pair_contrast_model import EPOCHS, ORIGINAL, RESULTS, read_manifest
from experiments.maestro_e_pair_contrast_eval import FEATURES, RAW, check_splits, count_joins, load_samples
from experiments.maestro_e_pair_eval import evaluate, match_targets, prepare_counts, read_truth, select_threshold, work_interval
from experiments.maestro_e_pair_model import SEED, training_weights
from experiments.note_sequence import OUTPUT, RADIUS, FIELDS

CHECKPOINT = Path(__file__).resolve().parent / 'outputs/note_sequence_models/attention.pt'


class NoteEncoder(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.embed = nn.Linear(len(FIELDS)-1, 24)
        self.register_buffer('frequencies', torch.logspace(-.5, 1.5, 12))
        self.attention = nn.MultiheadAttention(24, 2, batch_first=True)
        self.norm = nn.LayerNorm(24)
        self.ff = nn.Sequential(nn.Linear(24, 48), nn.GELU(), nn.Linear(48, 24))
        self.final = nn.LayerNorm(24)
        self.head = nn.Linear(24, 1)

    def forward(self, x):
        valid = x[:,:,:2].any(-1)
        phase = x[:,:,-1:] * self.frequencies
        events = self.embed(x[:,:,:-1]) + torch.cat([phase.sin(), phase.cos()], -1)
        if self.mode == 'attention':
            mixed, weights = self.attention(events, events, events, key_padding_mask=~valid)
            center = mixed[:,RADIUS]
            weights = weights[:,RADIUS]
        else:
            weights = valid.float() / valid.sum(1, keepdim=True)
            value = F.linear(events, self.attention.in_proj_weight[48:], self.attention.in_proj_bias[48:])
            center = self.attention.out_proj((weights.unsqueeze(-1) * value).sum(1))
        center = self.norm(events[:,RADIUS] + center)
        return self.head(self.final(center + self.ff(center))).flatten(), weights


def training_block(sources, split):
    xs, ys, works = [], [], []
    for rows, raw, features in sources:
        for r in rows:
            if r['split'] != split:
                continue
            sid = r['sample_id']
            with np.load(features/(sid+'.npz')) as data:
                y = match_targets(data, read_truth(raw/sid/'truth.json'))
            xs.append(np.load(OUTPUT/(sid+'.npy')))
            ys.extend(y)
            works.extend([r['work_id']] * len(y))
    y = np.array(ys)
    return [torch.as_tensor(v, dtype=torch.float32) for v in (np.concatenate(xs), y, training_weights(np.array(works), y))]


def train(mode, train_set, validation):
    torch.manual_seed(SEED)
    model = NoteEncoder(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.001)
    x,y,w = train_set
    best = float('inf')
    for epoch in range(1, EPOCHS+1):
        model.train()
        for idx in torch.randperm(len(y)).split(64):
            loss = F.binary_cross_entropy_with_logits(model(x[idx])[0], y[idx], weight=w[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
        model.eval()
        with torch.no_grad():
            vx,vy,vw = validation
            loss = F.binary_cross_entropy_with_logits(model(vx)[0],vy,weight=vw).item()
            if loss < best:
                best, best_epoch, state = loss, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, best_epoch


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    old, rows = read_manifest(ORIGINAL), read_manifest(RESULTS)
    check_splits(rows, old)
    hard = (rows, RAW, FEATURES)
    train_set = training_block([(old, RAW.parent/'maestro_e_pairs_data', RAW.parent/'maestro_e_pair_features'), hard], 'train')
    validation = training_block([hard], 'validation')
    report = {}
    for mode in ('mean', 'attention'):
        model, epoch = train(mode, train_set, validation)
        entry = report[mode] = dict(epoch=epoch)
        for split in ('validation', 'test'):
            samples, _ = load_samples(rows, split)
            probs = {}
            with torch.inference_mode():
                for sid in samples:
                    x = torch.from_numpy(np.load(OUTPUT/(sid+'.npy')))
                    probs[sid] = model(x)[0].sigmoid().numpy() if len(x) else np.empty(0)
            clips = prepare_counts(samples, probs)
            if split == 'validation':
                entry['threshold'] = select_threshold(clips)
            cutoff = entry['threshold']
            entry[split] = {**evaluate(clips, cutoff), **count_joins(samples, clips, cutoff)}
        CHECKPOINT.parent.mkdir(exist_ok=True, parents=True)
        torch.save(dict(state=model.state_dict(), threshold=cutoff, mode=mode), CHECKPOINT.with_name(mode+'.pt'))
        print(mode, entry['test']['all'], flush=True)
    report['paired_f1_interval'] = work_interval(report['mean']['test'], report['attention']['test'])
    (RESULTS/'note_transformer.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
