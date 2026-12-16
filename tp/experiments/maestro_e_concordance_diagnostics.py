"""Measure timing sensitivity and within-work modality reliance on development works."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from experiments.maestro_e_baseline import matched_onsets
from experiments.maestro_e_verifier_eval import KINDS, evaluate


PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / 'experiments/results/maestro_e_verifier/manifest.csv'
OUTPUTS = PROJECT / 'experiments/outputs'
RESULTS = PROJECT / 'experiments/results/maestro_e_concordance'
SEEDS = tuple(range(8))


def proposal_timing(songs, correct_events=None):
    """Count possible event matches at wider tolerances with the candidate times held fixed."""
    per_work = {}
    for sid, song in songs.items():
        classes = {}
        for k, name in enumerate(KINDS):
            mask = song['kind'] == k
            pred = np.column_stack((song['pitch'][mask], song['time'][mask]))
            truth = song[f'{name}_events']
            score = song['score'][mask]
            center = score.shape[1] // 2, score.shape[2] // 2
            counts = {f'matches_{ms}ms': matched_onsets(pred, truth, ms / 1000) for ms in (50, 100, 200)}
            if correct_events is not None:
                false = pred[song['target'][mask] == 0]
                counts['false_candidates'] = len(false)
                counts['false_matching_correct_50ms'] = matched_onsets(false, correct_events[sid], .05)
            classes[name] = {**counts, 'proposals': len(pred), 'labels': len(truth),
                             'score_onset_at_center': int(np.count_nonzero(score[:, center[0], center[1]]))}
        per_work[sid] = classes
    keys = next(iter(per_work.values()))['missing'].keys()
    pooled = {name: {key: sum(row[name][key] for row in per_work.values()) for key in keys} for name in KINDS}
    return {'pooled': pooled, 'per_work': per_work}


def donor_indices(song, rng):
    """Choose one different donor per eligible candidate, preserving type and pitch."""
    kind, pitch = song['kind'], song['pitch']
    order = np.arange(len(kind))
    for k, p in np.unique(np.column_stack((kind, pitch)), axis=0):
        group = np.flatnonzero((kind == k) & (pitch == p))
        if len(group) > 1:
            cycle = rng.permutation(group)
            order[cycle] = np.roll(cycle, 1)
    return order


def binary_loss(target, probability):
    y = np.asarray(target, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64).clip(1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def context_diagnostic(predict_songs, songs, thresholds):
    """Positive loss delta means aligned inputs better predict the fixed 50ms target."""
    original = predict_songs(songs)
    reference = evaluate(songs, original, thresholds)['classes']
    report = {'original': reference, 'thresholds': thresholds, 'modalities': {}}
    for modality in ('audio', 'score'):
        runs = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            changed, swaps, patch_changed = {}, {}, {}
            for sid, song in songs.items():
                donor = donor_indices(song, rng)
                patch = song[modality][donor]
                changed[sid] = {**song, modality: patch}
                swaps[sid] = donor != np.arange(len(donor))
                patch_changed[sid] = np.any(patch != song[modality], axis=(1, 2))
            probabilities = predict_songs(changed)
            events = evaluate(songs, probabilities, thresholds)['classes']
            measures = {}
            for k, name in enumerate(KINDS):
                loss_delta, work_loss = [], {}
                different = flips = 0
                for sid, song in songs.items():
                    mask = swaps[sid] & (song['kind'] == k)
                    if not mask.any():
                        continue
                    y = song['target'][mask]
                    p, q = original[sid][mask], probabilities[sid][mask]
                    delta = binary_loss(y, q) - binary_loss(y, p)
                    loss_delta.append(delta)
                    work_loss[sid] = float(delta.mean())
                    different += int(np.count_nonzero(patch_changed[sid] & mask))
                    flips += int(np.count_nonzero((q >= thresholds[name]) != (p >= thresholds[name])))
                joined = np.concatenate(loss_delta) if loss_delta else np.empty(0)
                original_f1, perturbed_f1 = reference[name]['f1'], events[name]['f1']
                measures[name] = {
                    'eligible': len(joined), 'changed_patches': different, 'decisions_changed': flips,
                    'bce_delta_eligible': float(joined.mean()) if len(joined) else None,
                    'bce_delta_per_work': work_loss,
                    'f1_delta_all': perturbed_f1 - original_f1 if None not in (original_f1, perturbed_f1) else None,
                }
            runs.append({'seed': seed, 'classes': measures})
        summary = {}
        for name in KINDS:
            records = [run['classes'][name] for run in runs]
            work_ids = records[0]['bce_delta_per_work']
            work_means = {sid: float(np.mean([r['bce_delta_per_work'][sid] for r in records])) for sid in work_ids}
            values = {field: [r[field] for r in records if r[field] is not None] for field in
                      ('bce_delta_eligible', 'changed_patches', 'decisions_changed', 'f1_delta_all')}
            summary[name] = {f'mean_{field}': float(np.mean(nums)) if nums else None for field, nums in values.items()}
            summary[name].update(eligible=records[0]['eligible'], works_with_eligible=len(work_ids),
                                 seeds_positive_bce=sum(v > 0 for v in values['bce_delta_eligible']),
                                 works_positive_mean_bce=sum(v > 0 for v in work_means.values()))
        report['modalities'][modality] = {'summary': summary, 'runs': runs}
    return report


def main():
    import torch
    from experiments.maestro_e_verifier_train import CandidateVerifier, load_songs, predict

    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='task', required=True)
    subs.add_parser('timing')
    ctx = subs.add_parser('context')
    ctx.add_argument('--model', choices=['previous', 'concordance'], required=True)
    ctx.add_argument('--thresholds', nargs=2, type=float, metavar=('MISSING', 'EXTRA'))
    args = parser.parse_args()
    with MANIFEST.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    features = OUTPUTS / 'maestro_e_verifier_features'
    val = load_songs(rows, 'validation', features)
    if args.task == 'timing':
        from src.events import load_midi
        result = {'method': 'Widen scoring window only, without moving any event. Wider matches can occur by chance. False candidates use the original assigned 50ms targets. One-to-one overlaps against labelled correct notes are measured separately.'}
        for split, songs in [('train', load_songs(rows, 'train', features)), ('validation', val)]:
            correct = {}
            for sid in songs:
                notes = load_midi(PROJECT / 'data/maestro_e' / sid / 'correct.mid', annotate=False)
                correct[sid] = [(n.pitch, n.onset) for n in notes]
            result[split] = proposal_timing(songs, correct)
        name = 'onset_diagnostic'
    else:
        if not torch.cuda.is_available():
            parser.error('GPU inference requires CUDA.')
        if args.model == 'previous':
            checkpoint = OUTPUTS / 'maestro_e_verifiers/joint.pt'
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
            model = CandidateVerifier(len(state['meta_names']), 'joint').to('cuda')
            model.load_state_dict(state['state_dict'])
            thresholds = state['thresholds']
        else:
            from experiments.maestro_e_concordance_train import load_model, predict
            if args.thresholds is None:
                parser.error('Provide the frozen calibration thresholds for concordance.')
            checkpoint = OUTPUTS / 'maestro_e_concordance_models/joint.pt'
            model = load_model(checkpoint)
        if args.thresholds is not None:
            thresholds = dict(zip(KINDS, args.thresholds, strict=True))
        result = context_diagnostic(lambda s: predict(model, s), val, thresholds)
        result.update(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      method='8 fixed within-work, same pitch and kind donor derangements. BCE differences are perturbed minus aligned on eligible candidates, F1 differences on all events. Repeat seeds share works and are descriptive.')
        name = f'context_{args.model}'
    result['manifest_sha256'] = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / f'{name}.json'
    staged = output.with_suffix('.tmp')
    staged.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(staged, output)
    print(output)


if __name__ == '__main__':
    main()
