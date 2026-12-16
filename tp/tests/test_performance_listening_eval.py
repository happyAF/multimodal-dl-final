import pytest

from experiments.performance_listening_eval import evaluate


def key():
    def note(i, joint, timing, pool="mxl_rule"):
        return dict(id=str(i), kind="note", start=i - .4, end=i + .4, time=i, expected=60, played=61,
                    bar=i, beat=1., rule=pool == "mxl_rule", timing=timing, joint=joint, pool=pool)
    return {"review_id": "rk1", "trials": [
        note(1, True, False), note(2, False, True), note(3, True, True), note(4, True, False),
        note(5, False, False, "midi_edition"), dict(id="w", kind="window", start=6., end=8.),
    ]}


def test_only_judged_mxl_targets_contribute_to_paired_counts():
    answers = {i: {"verdict": v} for i, v in [("1", "matches"), ("2", "different"), ("3", "unsure"),
                                                ("5", "different")]}
    answers["w"] = {"verdict": "found", "missed": [{"time": 7., "expected": 66}], "comment": "off pitch"}
    result = evaluate(key(), {"review_id": "rk1", "answers": answers})
    assert not result["complete"]
    assert result["note_verdicts_by_pool"]["mxl_rule"] == dict(pending=1, matches=1, different=1, unsure=1)
    assert result["note_verdicts_by_pool"]["midi_edition"]["different"] == 1
    methods = result["methods_on_judged_mxl_rule_notes"]
    assert methods["rule"] == dict(confirmed_alerts=1, false_alerts=1, omitted_differences=0, matching_unflagged=0)
    assert methods["joint"] == dict(confirmed_alerts=0, false_alerts=1, omitted_differences=1, matching_unflagged=0)
    assert methods["timing"] == dict(confirmed_alerts=1, false_alerts=0, omitted_differences=0, matching_unflagged=1)
    assert result["window_findings"] == [dict(trial_id="w", time=7., expected=66, played=None)]
    answers["4"] = {"verdict": "unsure"}
    assert evaluate(key(), {"review_id": "rk1", "answers": answers})["complete"]


@pytest.mark.parametrize("review", [
    {"review_id": "wrong", "answers": {}},
    {"review_id": "rk1", "answers": {"unknown": {}}},
    {"review_id": "rk1", "answers": {"1": {"verdict": "found"}}},
    {"review_id": "rk1", "answers": {"w": {"verdict": "found", "missed": []}}},
    {"review_id": "rk1", "answers": {"w": {"verdict": "found", "missed": [{"time": 5.9}]}}},
    {"review_id": "rk1", "answers": {"w": {"verdict": "found", "missed": [{"time": 7.}, {"time": 7.}]}}},
])
def test_mismatched_and_inconsistent_labels_are_rejected(review):
    with pytest.raises(ValueError):
        evaluate(key(), review)


def test_window_cannot_count_same_reviewed_note_twice():
    duplicate = key()
    duplicate["trials"][-1]["start"] = 4.9
    with pytest.raises(ValueError, match="overlaps"):
        evaluate(duplicate, {"review_id": "rk1", "answers": {}})
