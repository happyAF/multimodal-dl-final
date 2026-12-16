import numpy as np
import pytest

from experiments.maestro_e_pair_eval import (
    EVENT_KEYS, evaluate, independent_pairs, match_targets, prepare_counts, select_threshold,
)


def candidates(events):
    return {key: np.array([e[i] for e in events]) for i, key in enumerate(EVENT_KEYS)}


def test_pair_match_requires_both_pitches_score_identity_and_observed_time():
    target = ('n2', 38, 43, 1.)
    alternatives = [('n1', 38, 43, 1.), ('n2', 37, 43, 1.), ('n2', 38, 44, 1.),
                    ('n2', 38, 43, 1.051), ('n2', 38, 43, .964), ('n2', 38, 43, 1.002)]
    got = match_targets(candidates(alternatives), [dict(zip(EVENT_KEYS, target))])
    assert got.tolist() == [0, 0, 0, 0, 0, 1]


def test_missed_pairs_and_unedited_control_false_alerts_are_counted():
    row = ('n1', 38, 43, 1.)
    absent = ('n2', 60, 62, 6.)
    truth = [dict(zip(EVENT_KEYS, event)) for event in (row, absent)]
    samples = {'ed': dict(candidates=candidates([row]), truth=truth, work_id='w', condition='edited', duration_s=10),
               'co': dict(candidates=candidates([row]), truth=[], work_id='w', condition='clean', duration_s=10)}
    counts = prepare_counts(samples, {'ed': [.45], 'co': [.4]})
    assert select_threshold(counts) == .41
    base = evaluate(counts, 0)
    assert [base['all'][k] for k in ('tp', 'fp', 'fn')] == [1, 1, 1]
    assert base['conditions']['clean']['fp_per_min'] == 6.
    assert evaluate(counts, .41)['all']['rule_tp_retention'] == 1.


def test_enforce_one_dtw_pair_for_each_score_note_before_threshold_search():
    row = ('n1', 38, 43, 1.)
    samples = {'x': dict(candidates=candidates([row, row]), truth=[], work_id='w', condition='clean', duration_s=10)}
    with pytest.raises(ValueError, match='multiple substitutions'):
        prepare_counts(samples, {'x': [.9, .9]})


def test_both_ends_must_match_independent_edits_to_call_false_join():
    rows = [('n1', 38, 43, 1.), ('n2', 60, 62, 6.)]
    sample = dict(candidates=candidates(rows), truth=[], work_id='w', condition='edited', duration_s=10,
                  independent_missing=[{'ref_id': 'n1'}, {'ref_id': 'n2'}],
                  independent_extra=[{'played_time': 1.02, 'played_pitch': 43}, {'played_time': 6., 'played_pitch': 63}])
    data = {'x': sample}
    clips = prepare_counts(data, {'x': [.4, .8]})
    assert independent_pairs(data, clips, .3) == 1
    assert independent_pairs(data, clips, .5) == 0
