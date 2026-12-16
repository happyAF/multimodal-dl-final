import pytest

from experiments.performance_demo import score_excerpt
from src.events import NoteEvent


def test_end_beat_includes_chord_and_only_trims_final_pass():
    notes = [
        NoteEvent(55, 0, .5, measure=1, beat=1, qpos=0, id="r0"),
        NoteEvent(60, 5.5, .5, measure=2, beat=2.5, qpos=5.5, id="r1"),
        NoteEvent(64, 5.5, .5, measure=2, beat=2.5, qpos=5.5, id="r2"),
        NoteEvent(67, 6, .5, measure=2, beat=3, qpos=6, id="r3"),
    ]
    excerpt = score_excerpt(notes, [(1, 2), (1, 2)], end_beat=2.5)
    assert [note.id for note in excerpt] == [
        "0.r0", "0.r1", "0.r2", "0.r3", "1.r0", "1.r1", "1.r2",
    ]
    assert (excerpt[-1].measure, excerpt[-1].beat) == (2, 2.5)
    assert score_excerpt(notes, None) == notes


@pytest.mark.parametrize("end_beat", [0.9, float("nan"), float("inf")])
def test_invalid_end_beat(end_beat):
    with pytest.raises(ValueError, match="finite and at least 1"):
        score_excerpt([], [(1, 2)], end_beat)


def test_end_beat_requires_explicit_section():
    with pytest.raises(ValueError, match="--section"):
        score_excerpt([], None, 2)
