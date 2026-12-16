import numpy as np

from experiments.maestro_e_pair_features import pair_inputs
from src.align import TimeMap
from src.compare import compare
from src.events import NoteEvent


def test_inputs_preserve_substitution_identity_and_both_pitch_views_use_observed_time():
    ref = [NoteEvent(60, .40, .25, 80, id='r1'), NoteEvent(67, 1.0, .25, 80, id='r2')]
    played = [NoteEvent(62, .48, .25, 75, id='p1'), NoteEvent(67, 1.0, .25, 80, id='p2')]
    identity = TimeMap(np.array([0., 2.]), np.array([0., 2.]))
    comparison = compare(ref, played, time_map=identity)
    cqt = np.zeros((100, 88), dtype=np.float32)
    cqt[24, 62 - 21] = 1
    inputs = pair_inputs(ref, played, cqt, 2., comparison)
    assert inputs['ref_id'].tolist() == ['r1']
    assert inputs['played_time'].tolist() == [.48]
    assert inputs['expected_time'].tolist() == [.4]
    assert inputs['expected_pitch'][0] == 60 and inputs['played_pitch'][0] == 62
    assert inputs['audio'].shape == inputs['score'].shape == (1, 2, 25, 25)
    assert inputs['audio'][0, 1, 12, 12] > inputs['audio'][0, 0, 12, 12]
    assert inputs['score'][0, 0, 8, 12] == 1
    assert inputs['score'][0, 1, 8, 12] == 0
    assert 'target' not in inputs


def test_all_correct_and_empty_transcription_have_no_pairs_with_stable_shapes():
    notes = [NoteEvent(62, .2, .2, 85, id='r0')]
    for played in [notes, []]:
        inputs = pair_inputs(notes, played, np.zeros((25, 88)), .5)
        assert inputs['ref_id'].size == 0
        assert inputs['audio'].shape == inputs['score'].shape == (0, 2, 25, 25)
        assert inputs['meta'].shape == (0, len(inputs['meta_names']))
