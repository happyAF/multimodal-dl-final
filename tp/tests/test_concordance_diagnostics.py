import numpy as np

from experiments.maestro_e_concordance_diagnostics import context_diagnostic, donor_indices, proposal_timing


def test_within_type_pitch_swap_distinguishes_value_from_sensitivity():
    # Missing pair is perfectly predicted by audio; the score is constant.
    song = {'kind': np.array([0, 0, 0, 1]), 'pitch': np.array([60, 60, 62, 60]),
            'time': np.array([1., 2., 3., 4.]), 'target': np.array([1, 0, 0, 0]),
            'audio': np.array([.9, .1, .1, .1])[:, None, None], 'score': np.ones((4, 1, 1)),
            'missing_events': np.array([[60, 1.], [62, 3.08]]), 'extra_events': np.empty((0, 2))}
    order = donor_indices(song, np.random.default_rng(1))
    np.testing.assert_array_equal(order, [1, 0, 2, 3])
    songs = {'x': song}

    def prob(samples):
        return {sid: row['audio'][:, 0, 0] for sid, row in samples.items()}

    result = context_diagnostic(prob, songs, {'missing': .5, 'extra': .5})
    acoustic = result['modalities']['audio']['summary']['missing']
    symbolic = result['modalities']['score']['summary']['missing']
    assert acoustic['mean_changed_patches'] == acoustic['mean_decisions_changed'] == 2
    assert acoustic['mean_bce_delta_eligible'] > 0 and acoustic['mean_f1_delta_all'] < 0
    assert symbolic['eligible'] == 2 and symbolic['mean_changed_patches'] == 0
    assert symbolic['mean_bce_delta_eligible'] == symbolic['mean_f1_delta_all'] == 0
    assert result['modalities']['score']['summary']['extra']['mean_bce_delta_eligible'] is None
    counts = proposal_timing(songs, {'x': [(60, 2.02)]})['pooled']['missing']
    assert (counts['matches_50ms'], counts['matches_100ms'], counts['matches_200ms']) == (1, 2, 2)
    assert counts['false_candidates'] == 2 and counts['false_matching_correct_50ms'] == 1
