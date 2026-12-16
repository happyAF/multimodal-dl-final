import numpy as np

from experiments.maestro_e_concordance_inputs import MODES, cell_weights, concordance_descriptors, design_matrix


def candidate():
    return {"meta": np.zeros((1, 10), np.float32), "kind": np.zeros(1, np.uint8),
            "score": np.zeros((1, 25, 25), np.float32), "audio": np.zeros((1, 25, 25), np.float32)}


def test_score_conditioned_acoustics_use_the_scored_pitch_and_lag():
    song = candidate()
    audio, score = song["audio"], song["score"]
    score[0, 12, [12, 17]] = 1
    # Target pitch sounds 80 ms late; a separate chord tone starts on time.
    audio[0, 16, 12] = 2
    audio[0, 12, 17] = 1
    columns = concordance_descriptors(audio, audio, score)
    by_lag = np.concatenate(columns[:12], axis=1).reshape(3, 2, 2)
    np.testing.assert_array_equal(by_lag[:, 0, :], [[0, 0], [0, 1], [2, 0]])
    assert columns[-1].item() == 2
    score[0, 15, 12] = 1
    assert concordance_descriptors(audio, audio, score)[-1].item() == 0


def test_each_ablation_uses_only_its_named_context():
    base = candidate()
    edited = candidate()
    edited["score"][0, 11, 12] = 1
    for mode in MODES:
        changed = not np.array_equal(design_matrix(base, mode), design_matrix(edited, mode))
        assert changed == (mode in ("metadata_score", "joint"))
    edited = candidate()
    edited["audio"][0, 12, 12] = 1
    for mode in MODES:
        changed = not np.array_equal(design_matrix(base, mode), design_matrix(edited, mode))
        assert changed == (mode in ("metadata_audio", "joint"))


def test_candidate_free_work_has_valid_matrices():
    empty = {key: value[:0] for key, value in candidate().items()}
    for mode in MODES:
        assert design_matrix(empty, mode).shape == (0, design_matrix(candidate(), mode).shape[1])


def test_each_present_work_type_target_cell_has_equal_weight():
    k = np.array([0, 0, 0, 0, 1, 1])
    y = np.array([0, 0, 0, 1, 0, 0])
    w = cell_weights(k, y)
    for kind, label in ((0, 0), (0, 1), (1, 0)):
        assert w[(k == kind) & (y == label)].sum() == 1
