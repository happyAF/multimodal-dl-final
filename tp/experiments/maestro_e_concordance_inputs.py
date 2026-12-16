"""Pitch-centred features from an existing candidate's two aligned 25 × 25 grids."""

import numpy as np


MODES = ("metadata", "metadata_audio", "metadata_score", "joint")
CENTER = 12
LAGS = (-4, 0, 4)


def time_bands(values, reduction):
    """Five adjacent 100 ms bands from earliest to latest, with the candidate in band 3."""
    return reduction(values.reshape(len(values), 5, 5), axis=2)


def audio_descriptors(audio, flux):
    target = audio[:, :, CENTER]
    adjacent = audio[:, :, [CENTER - 2, CENTER - 1, CENTER + 1, CENTER + 2]].mean(axis=2)
    return [time_bands(target, np.mean), time_bands(target - adjacent, np.mean),
            time_bands(flux[:, :, CENTER], np.max)]


def score_descriptors(score):
    target = score[:, :, CENTER]
    others = score.sum(axis=2) - target
    return [time_bands(target, np.sum), time_bands(others, np.sum)]


def concordance_descriptors(audio, flux, score):
    # Keep a common 17-frame score interval so all three lags use identical notes.
    score_onsets = score[:, 4:21]
    target = score_onsets[:, :, CENTER]
    target_count = np.maximum(target.sum(axis=1), 1)
    other = score_onsets.copy()
    other[:, :, CENTER] = 0
    other_count = np.maximum(other.sum(axis=(1, 2)), 1)
    features = []
    for lag in LAGS:
        for source in (audio, flux):
            aligned = source[:, 4 + lag:21 + lag]
            support_target = (aligned[:, :, CENTER] * target).sum(axis=1) / target_count
            support_other = (aligned * other).sum(axis=(1, 2)) / other_count
            features.extend((support_target[:, None], support_other[:, None]))
    # Exclude any score onset within ±40 ms before measuring unmatched target-pitch attacks.
    nearby = np.maximum.reduce([score[:, start:start + 17, CENTER] for start in range(2, 7)])
    unmatched_attack = (flux[:, 4:21, CENTER] * (1.0 - nearby)).max(axis=1)
    features.append(unmatched_attack[:, None])
    return features


def design_matrix(song, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown concordance model mode {mode}")
    meta = np.asarray(song["meta"], dtype=np.float32)
    kind = np.asarray(song["kind"], dtype=np.float32)
    if meta.ndim != 2 or kind.shape != (len(meta),) or not np.isin(kind, (0, 1)).all():
        raise ValueError("Candidate kinds must match metadata rows.")
    features = [meta, kind[:, None]]
    shape = (len(kind), 25, 25)
    if mode in ("metadata_audio", "joint"):
        audio = np.asarray(song["audio"], dtype=np.float32)
        if audio.shape != shape:
            raise ValueError("CQT input must have 25 time frames and 25 pitch bins per candidate.")
        flux = np.maximum(np.diff(audio, axis=1, prepend=audio[:, :1]), 0)
        features.extend(audio_descriptors(audio, flux))
    if mode in ("metadata_score", "joint"):
        score = np.asarray(song["score"], dtype=np.float32)
        if score.shape != shape or not np.isin(score, (0, 1)).all():
            raise ValueError("Score input must be a 25 × 25 onset grid per candidate.")
        features.extend(score_descriptors(score))
    if mode == "joint":
        features.extend(concordance_descriptors(audio, flux, score))
    matrix = np.concatenate(features, axis=1)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite features in the candidate input.")
    return matrix


def cell_weights(kinds, targets):
    """Each represented error type and target class in this work receives equal total weight."""
    kinds = np.asarray(kinds)
    targets = np.asarray(targets)
    if kinds.shape != targets.shape or kinds.ndim != 1 or not np.isin(targets, (0, 1)).all():
        raise ValueError("Training needs one binary target per candidate.")
    cell = 2 * kinds.astype(np.int64) + targets.astype(np.int64)
    return 1.0 / np.bincount(cell, minlength=4)[cell]
