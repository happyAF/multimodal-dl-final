"""Score filtered Transkun + DTW candidates against all MAESTRO-E note annotations."""

import numpy as np

from experiments.maestro_e_baseline import matched_onsets


KINDS = ("missing", "extra")
TOLERANCE = 0.05
MIN_RETENTION = 0.90
GRID = tuple(n / 100 for n in range(101))


def _inputs(songs, scores):
    if not songs or songs.keys() != scores.keys():
        raise ValueError("Provide one prediction vector per work in a nonempty split.")
    inputs = {}
    for song_id, sample in songs.items():
        kind = np.asarray(sample["kind"])
        pitch = np.asarray(sample["pitch"])
        time = np.asarray(sample["time"])
        prob = np.asarray(scores[song_id], dtype=np.float64)
        if (kind.ndim != 1 or not (kind.shape == pitch.shape == time.shape == prob.shape)
                or not np.isin(kind, (0, 1)).all() or not np.isfinite(time).all()
                or not np.equal(pitch, np.floor(pitch)).all() or not np.isfinite(pitch).all()):
            raise ValueError(f"Invalid candidate events for {song_id}")
        if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
            raise ValueError(f"Verifier scores must be probabilities for {song_id}")
        grouped = {}
        for index, name in enumerate(KINDS):
            truth = np.asarray(sample[f"{name}_events"], dtype=np.float64)
            if truth.ndim != 2 or truth.shape[1] != 2 or not np.isfinite(truth).all():
                raise ValueError(f"Invalid {name} reference events for {song_id}")
            keep = kind == index
            grouped[name] = (np.column_stack((pitch[keep], time[keep])), prob[keep], truth)
        inputs[song_id] = grouped
    return inputs


def _counts(group, threshold):
    events, scores, truth = group
    kept = events[scores >= threshold]
    tp = matched_onsets(kept, truth, TOLERANCE)
    return np.array([tp, len(kept) - tp, len(truth) - tp], dtype=np.int64)


def _summary(counts, baseline):
    tp, fp, fn = map(int, counts)
    old_tp, old_fp, _ = map(int, baseline)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "tp_lost": old_tp - tp, "tp_retention": tp / old_tp if old_tp else None,
        "fp_saved": old_fp - fp, "fp_reduction": (old_fp - fp) / old_fp if old_fp else None,
    }


def select_thresholds(validation_songs, validation_scores, min_retention=MIN_RETENTION):
    """Maximize validation micro F1 per class, keeping at least 90% of baseline TPs."""
    if not 0 <= min_retention <= 1:
        raise ValueError("min_retention must lie in [0, 1].")
    songs = _inputs(validation_songs, validation_scores)
    thresholds = {}
    for name in KINDS:
        groups = [data[name] for data in songs.values()]
        base_tp = sum(_counts(g, 0.0)[0] for g in groups)
        best_key = None
        thresholds[name] = 0.0
        if not base_tp:
            continue
        for threshold in GRID:
            tp, fp, fn = np.sum([_counts(g, threshold) for g in groups], axis=0)
            if tp < min_retention * base_tp:
                continue
            key = (2 * tp / (2 * tp + fp + fn), tp, -fp, -threshold)
            if best_key is None or key > best_key:
                best_key = key
                thresholds[name] = threshold
    return thresholds


def evaluate(songs, scores, thresholds):
    """Return per-work and pooled strict event counts; retain unproposed gold as FNs."""
    groups = _inputs(songs, scores)
    if set(thresholds) != set(KINDS) or not all(0 <= t <= 1 for t in thresholds.values()):
        raise ValueError("Provide a probability threshold per class.")
    has_windows = ["clean_windows" in song for song in songs.values()]
    if any(has_windows) and not all(has_windows):
        raise ValueError("Provide clean-window metadata for every work or none.")
    totals = np.zeros((2, 3), dtype=np.int64)
    baselines = np.zeros_like(totals)
    per_work = {}
    clean_seconds = 0.0
    clean_alerts = {name: 0 for name in KINDS}
    for song_id, group in groups.items():
        windows = np.asarray(songs[song_id].get("clean_windows", []), dtype=np.float64).reshape(-1, 2)
        exposure = float(np.sum(windows[:, 1] - windows[:, 0]))
        clean_seconds += exposure
        classes, alerts = {}, {}
        for index, name in enumerate(KINDS):
            threshold = thresholds[name]
            counts = _counts(group[name], threshold)
            base = _counts(group[name], 0.0)
            classes[name] = _summary(counts, base)
            totals[index] += counts
            baselines[index] += base
            events, prob, _ = group[name]
            retained = events[prob >= threshold, 1]
            alerts[name] = sum(int(np.count_nonzero((start <= retained) & (retained < end)))
                               for start, end in windows)
            clean_alerts[name] += alerts[name]
        per_work[song_id] = {"classes": classes}
        if all(has_windows):
            per_work[song_id]["clean"] = {"seconds": exposure, "alerts": alerts,
                                          "windows_s": windows.tolist()}
    output = {"works": len(songs), "thresholds": dict(thresholds), "per_work": per_work,
              "classes": {name: _summary(totals[i], baselines[i]) for i, name in enumerate(KINDS)},
              "micro": _summary(totals.sum(axis=0), baselines.sum(axis=0))}
    if all(has_windows):
        total_alerts = sum(clean_alerts.values())
        output["clean"] = {"seconds": clean_seconds, "alerts": clean_alerts, "total": total_alerts,
                           "per_min": 60 * total_alerts / clean_seconds if clean_seconds else None}
    return output


def fit_scalar(train_songs):
    """Train two standardized L2 logistic regressions using candidate metadata only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    kinds = np.concatenate([song["kind"] for song in train_songs.values()])
    meta = np.concatenate([song["meta"] for song in train_songs.values()])
    targets = np.concatenate([song["target"] for song in train_songs.values()])
    models = {}
    for index, name in enumerate(KINDS):
        mask = kinds == index
        y = targets[mask]
        if not len(y):
            # Preserve unseen candidate types on a new recording.
            models[name] = 1.0
            continue
        if len(np.unique(y)) == 1:
            models[name] = float(y[0])
            continue
        scaler = StandardScaler().fit(meta[mask])
        lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        lr.fit(scaler.transform(meta[mask]), y)
        models[name] = (scaler, lr)
    return models


def predict_scalar(models, songs):
    output = {}
    for song_id, song in songs.items():
        kinds, meta = song["kind"], song["meta"]
        probabilities = np.empty(len(kinds), dtype=np.float64)
        for index, name in enumerate(KINDS):
            mask = kinds == index
            if not np.any(mask):
                continue
            fitted = models[name]
            if isinstance(fitted, float):
                probabilities[mask] = fitted
            else:
                scaler, model = fitted
                probabilities[mask] = model.predict_proba(scaler.transform(meta[mask]))[:, 1]
        output[song_id] = probabilities
    return output
