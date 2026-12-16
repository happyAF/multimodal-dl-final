import numpy as np

from experiments.maestro_e_concordance_eval import guarded_thresholds


def work(positive, negative):
    times = np.arange(len(positive) + len(negative), dtype=np.float64)
    pitch = np.full(len(times), 60)
    truth = np.column_stack((pitch[:len(positive)], times[:len(positive)]))
    return ({"kind": np.zeros(len(times)), "pitch": pitch, "time": times,
             "missing_events": truth, "extra_events": np.empty((0, 2))}, np.r_[positive, negative])


def test_calibration_preserves_small_work_despite_large_pool():
    large, large_scores = work([.9] * 99, [.3] * 30)
    small, small_scores = work([.11], [.02])
    thresholds = guarded_thresholds({"large": large, "small": small}, {"large": large_scores, "small": small_scores})
    assert .02 < thresholds["missing"] <= .11
    assert thresholds["extra"] == 0


def test_pooled_guard_is_stricter_than_per_work_guard():
    song, probabilities = work([.9] * 9 + [.15], [.4] * 40 + [.01])
    thresholds = guarded_thresholds({"one": song}, {"one": probabilities})
    assert .01 < thresholds["missing"] <= .15
