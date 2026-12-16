import numpy as np
import pytest

from experiments.maestro_e_verifier_eval import evaluate, fit_scalar, predict_scalar, select_thresholds


def make_song(candidates, truth, kinds=None):
    return {"kind": np.zeros(len(candidates), dtype=int) if kinds is None else np.array(kinds),
            "pitch": np.full(len(candidates), 60), "time": np.array(candidates),
            "missing_events": np.array([(60, time) for time in truth], dtype=float).reshape(-1, 2),
            "extra_events": np.empty((0, 2)), "clean_windows": np.array([[2., 7.]])}


def test_filter_reassigns_duplicate_candidate_and_counts_uncovered_reference():
    # The earlier candidate matches under the all-pass threshold. When it is
    # dropped, the retained later candidate can still claim the same label.
    song = make_song([0.98, 1.02, 3.0], [1.0, 8.0])
    out = evaluate({"s": song}, {"s": np.array([0.1, 0.9, 0.8])}, {"missing": 0.5, "extra": 0})
    row = out["classes"]["missing"]
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 1)
    assert row["tp_retention"] == 1 and row["fp_saved"] == 1
    assert out["clean"]["per_min"] == 12


def test_validation_guard_rejects_higher_f1_if_too_many_tps_are_lost():
    # Threshold .9 retains 8/10 TPs and removes 100 FPs. It fails the guard.
    positives = np.arange(20, 30)
    song = make_song([*positives, *np.arange(40, 140)], positives)
    scores = np.array([0.95] * 8 + [0.04] * 2 + [0.50] * 100)
    thresholds = select_thresholds({"s": song}, {"s": scores})
    assert thresholds == {"missing": 0.0, "extra": 0.0}
    assert evaluate({"s": song}, {"s": scores}, thresholds)["micro"]["tp"] == 10


def test_pool_never_matches_between_songs_or_classes():
    songs = {"one": make_song([9], [1]), "two": make_song([1], [9])}
    result = evaluate(songs, {key: np.ones(1) for key in songs}, {"missing": 0, "extra": 0})
    assert result["micro"]["tp"] == 0
    assert result["micro"]["fn"] == 2
    assert result["classes"]["extra"]["f1"] is None
    with pytest.raises(ValueError):
        evaluate(songs, {"one": [np.nan], "two": [2]}, {"missing": 0, "extra": 0})


def test_scalar_predictions_need_no_gold_and_support_a_single_class_in_training():
    train = {"s": {"kind": np.array([0, 0, 1, 1]), "meta": np.array([[-1], [1], [-1], [1]]),
                   "target": np.array([0, 1, 1, 1])}}
    evaluation = {"e": {key: value for key, value in train["s"].items() if key != "target"}}
    scores = predict_scalar(fit_scalar(train), evaluation)["e"]
    assert scores[0] < scores[1]
    np.testing.assert_equal(scores[2:], 1.)
    only_missing = {"s": {key: value[:2] for key, value in train["s"].items()}}
    absent_kind = predict_scalar(fit_scalar(only_missing), evaluation)["e"]
    np.testing.assert_equal(absent_kind[2:], 1.)
