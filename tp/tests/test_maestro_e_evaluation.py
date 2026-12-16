from types import SimpleNamespace

from experiments.maestro_e_baseline import active_clean_windows, error_onsets, matched_onsets
from src.events import NoteEvent


def test_pitch_substitution_uses_performance_clock_for_both_labels():
    # Missing-note labels in MAESTRO-E can be hundreds of milliseconds away
    # from the nominal score onset, even when the pitch is correct.
    ref = NoteEvent(pitch=60, onset=1.0, duration=0.2)
    played = NoteEvent(pitch=62, onset=1.51, duration=0.2)
    result = SimpleNamespace(results=[SimpleNamespace(kind="pitch", ref=ref, perf=played)],
                             time_map=lambda t: t + 0.5)
    assert error_onsets(result) == {"missing": [(60, 1.5)], "extra": [(62, 1.51)]}


def test_repeated_predictions_cannot_both_claim_one_annotation():
    predicted = [(60, 1.01), (60, 1.03), (61, 1.05)]
    assert matched_onsets(predicted, [(60, 1.02), (60, 1.12)], 0.05) == 1


def test_clean_windows_exclude_silence_boundaries_and_partial_tail():
    correct_onsets = [1.0, 5.5, 16.0, 20.5]
    error_onsets_s = [4.99]
    assert active_clean_windows(21.0, correct_onsets, error_onsets_s) == [[15, 20]]
