from music21 import chord, instrument, note, stream, tie

from src.score import events_from_score


def test_multivoice_chords_keep_only_individually_tied_pitches_across_barline():
    part = stream.Part()
    part.insert(0, instrument.Piano())
    for number, tag in [(1, "start"), (2, "stop")]:
        bar = stream.Measure(number=number)
        upper, lower = stream.Voice(id="5"), stream.Voice(id="6")
        interval = chord.Chord(["G#3", "B3"], quarterLength=4)
        interval.notes[0].tie = tie.Tie(tag)
        bass = note.Note("G#2", quarterLength=4)
        bass.tie = tie.Tie(tag)
        upper.insert(0, interval)
        lower.insert(0, bass)
        bar.insert(0, upper)
        bar.insert(0, lower)
        part.append(bar)
    events, _, _ = events_from_score(stream.Score([part]), default_bpm=60)
    assert [(n.measure, n.name, n.duration) for n in events] == [
        (1, "G#2", 8), (1, "G#3", 8), (1, "B3", 4), (2, "B3", 4),
    ]


def test_shared_piano_key_has_one_attack_per_onset_and_per_instrument():
    staves = []
    for length, part_id in [(1, "P1"), (2, "P1"), (3, "P2")]:
        staff = stream.PartStaff()
        piano = instrument.Piano()
        piano.partId = part_id
        staff.insert(0, piano)
        bar = stream.Measure(number=1)
        bar.insert(0, note.Note("C4", quarterLength=length))
        if length == 1:
            bar.insert(2, note.Note("C4", quarterLength=1))
        staff.append(bar)
        staves.append(staff)
    events, _, _ = events_from_score(stream.Score(staves), default_bpm=60)
    assert [(n.qpos, n.pitch, n.duration, n.track) for n in events] == [
        (0, 60, 2, 0), (0, 60, 3, 2), (2, 60, 1, 0),
    ]
