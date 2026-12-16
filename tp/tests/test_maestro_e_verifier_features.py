import numpy as np

from experiments.maestro_e_baseline import error_onsets, matched_onsets
from experiments.maestro_e_verifier_features import KINDS, candidate_inputs, local_patches, match_targets
from src.align import TimeMap
from src.compare import CompareResult
from src.errors import NoteResult
from src.events import NoteEvent


def test_duplicate_proposals_use_closest_maximum_cardinality_assignment():
    candidates = np.array([[60, 0.04], [60, 0.06], [60, 0.08], [61, 0.06]])
    labels = np.array([[60, 0.039], [60, 0.079], [62, 0.06]])
    assert match_targets(candidates, labels).tolist() == [1, 0, 1, 0]
    # Greedily choosing the nearest available target for the first candidate would lose a match.
    chain = np.array([[60, 0.045], [60, 0.09]])
    truth = np.array([[60, 0.0], [60, 0.08]])
    assert match_targets(chain, truth).tolist() == [1, 1]


def test_window_padding_at_low_pitch_and_start_cannot_wrap():
    grid = np.zeros((30, 88), dtype=np.float32)
    grid[0, 0] = 1
    grid[-1, -1] = 99
    patches = local_patches(grid, [21, 127], [0.0, 9.0])
    assert patches.shape == (2, 25, 25)
    assert patches[0, 12, 12] == 1
    assert patches.sum() == 1


def test_proposal_times_and_raw_label_counts_follow_existing_comparison():
    ref = NoteEvent(60, 1, 0.2, velocity=80)
    perf = NoteEvent(62, 1.51, 0.2, velocity=60)
    mapping = TimeMap(np.array([0.0, 2.0]), np.array([0.5, 2.5]))
    row = NoteResult("pitch", ref, perf, 0.01, 1, 1.0, 1.0)
    comparison = CompareResult("dtw", [row], mapping)
    acoustic = np.ones((100, 88), dtype=np.float32)
    arrays = candidate_inputs([ref], [perf], acoustic, 2.0, comparison)
    baseline = error_onsets(comparison)
    for k, name in enumerate(KINDS):
        selected = arrays["kind"] == k
        events = np.column_stack((arrays["pitch"][selected], arrays["time"][selected]))
        assert events.tolist() == np.asarray(baseline[name]).tolist()
        assert match_targets(events, events).sum() == matched_onsets(events, events, 0.05)
    assert arrays["time"].tolist() == [1.5, 1.51]
    assert arrays["score"][0, 12, 12] == 1
    assert arrays["score"][1, 11, 10] == 1


def test_perfect_comparison_preserves_empty_input_shapes():
    note = NoteEvent(60, 0.5, 0.2, velocity=70)
    mapping = TimeMap(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    row = NoteResult("correct", note, note, 0.0, 1, 1.0, 0.5)
    arrays = candidate_inputs([note], [note], np.ones((50, 88)), 1.0,
                              CompareResult("dtw", [row], mapping))
    assert arrays["audio"].shape == arrays["score"].shape == (0, 25, 25)
    assert arrays["meta"].shape == (0, len(arrays["meta_names"]))
    assert arrays["kind"].shape == arrays["pitch"].shape == arrays["time"].shape == (0,)
