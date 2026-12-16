import numpy as np

from experiments.maestro_e_pair_contrast_eval import count_joins
from experiments.maestro_e_pair_eval import independent_pairs


def test_false_links_use_both_endpoints_and_timing_bands_include_cutoffs():
    candidates = {'ref_id': np.array(['a', 'b', 'c', 'd']), 'played_pitch': np.array([62, 67, 61, 70]),
                  'played_time': np.zeros(4), 'expected_time': np.array([.049, .050, .100, .090])}
    song = {'work_id': 'w', 'condition': 'edited', 'candidates': candidates,
            'independent_missing': [{'ref_id': k} for k in ('b', 'c', 'd')],
            'independent_extra': [{'played_pitch': 67, 'played_time': .049}, {'played_pitch': 61, 'played_time': .0},
                                  {'played_pitch': 70, 'played_time': .06}]}
    clips = {'x': {'target': np.array([1, 0, 0, 0]), 'prob': np.array([.7, .3, .9, .6])}}
    counts = count_joins({'x': song}, clips, .5)
    assert counts['independent_edits_joined'] == independent_pairs({'x': song}, clips, .5) == 1
    assert counts['timing_gap_bands']['50_to_under_100ms']['false_joins_proposed'] == 1
    assert counts['timing_gap_bands']['100ms_or_more']['false_joins_kept'] == 1
    assert counts['timing_gap_bands']['under_50ms']['true_pairs_kept'] == 1
