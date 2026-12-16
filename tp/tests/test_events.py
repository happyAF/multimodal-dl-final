import pretty_midi
import pytest

from src import fixtures
from src.events import (
    NoteEvent,
    annotate_measures,
    events_to_pretty_midi,
    group_onsets,
    load_midi,
    save_midi,
    to_dataframe,
)

BEAT = 60.0 / fixtures.TEMPO


@pytest.fixture
def melody_path(tmp_path):
    p = tmp_path / "melody.mid"
    save_midi(fixtures.melody_events(), p, tempo=fixtures.TEMPO)
    return p


@pytest.fixture
def twohand_path(tmp_path):
    p = tmp_path / "twohand.mid"
    save_midi(fixtures.melody_events() + fixtures.chord_events(), p, tempo=fixtures.TEMPO)
    return p


def test_melody_roundtrip(melody_path):
    events = load_midi(melody_path)
    ref = fixtures.melody_events()
    assert len(events) == len(ref) == 42
    for e, r in zip(events, ref):
        assert e.pitch == r.pitch
        assert e.onset == pytest.approx(r.onset, abs=1e-3)
        assert e.duration == pytest.approx(r.duration, abs=1e-3)


def test_ids_and_sorted(twohand_path):
    events = load_midi(twohand_path)
    assert [e.id for e in events] == [f"n{i}" for i in range(len(events))]
    keys = [(e.onset, e.pitch) for e in events]
    assert keys == sorted(keys)


def test_measure_and_beat(melody_path):
    events = load_midi(melody_path)
    # 1마디 1박: 첫 C5
    assert (events[0].measure, events[0].beat) == (1, 1.0)
    # 2마디 3박: G5 2분음표 (7번째 음)
    assert (events[6].name, events[6].measure, events[6].beat) == ("G5", 2, 3.0)
    # 마지막 음: 12마디 3박
    assert (events[-1].measure, events[-1].beat) == (12, 3.0)
    assert max(e.measure for e in events) == 12


def test_measure_with_time_signature_change():
    # 4/4 한 마디 후 3/4 로 변경 → 5번째 박은 2마디 1박, 8번째 박은 3마디 1박
    events = [NoteEvent(60, i * 0.5, 0.4) for i in range(8)]  # 120 BPM, 4분음표
    pm = events_to_pretty_midi(events, tempo=120)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(3, 4, 2.0))
    ann = annotate_measures(events, pm)
    assert [(e.measure, e.beat) for e in ann] == [
        (1, 1.0), (1, 2.0), (1, 3.0), (1, 4.0),
        (2, 1.0), (2, 2.0), (2, 3.0),
        (3, 1.0),
    ]


def test_group_onsets_chords(twohand_path):
    groups = group_onsets(load_midi(twohand_path))
    # 첫 박: 멜로디 C5 + 왼손 C3 E3 G3
    assert sorted(e.name for e in groups[0]) == ["C3", "C5", "E3", "G3"]
    # 2번째 박: 멜로디만
    assert [e.name for e in groups[1]] == ["C5"]
    # 왼손 화음 onset(짝수 박)은 모두 멜로디 onset과 겹치므로 그룹 수 = 멜로디 음 수
    assert len(groups) == 42


def test_group_onsets_tolerance():
    events = [NoteEvent(60, 0.0, 0.5), NoteEvent(64, 0.02, 0.5), NoteEvent(67, 0.05, 0.5)]
    assert [len(g) for g in group_onsets(events, tol=0.03)] == [2, 1]
    assert [len(g) for g in group_onsets(events, tol=0.06)] == [3]


def test_dataframe(melody_path):
    df = to_dataframe(load_midi(melody_path))
    assert list(df.columns[:3]) == ["pitch", "name", "onset"]
    assert len(df) == 42
