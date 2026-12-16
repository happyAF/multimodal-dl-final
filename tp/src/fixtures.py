"""테스트용 MIDI 생성.

실행: uv run python -m src.fixtures
  -> data/midi/twinkle_melody.mid  (오른손 멜로디만, 단선율)
  -> data/midi/twinkle_twohand.mid (오른손 멜로디 + 왼손 2분음표 화음)
  -> data/midi/ode_melody.mid      (Ode to Joy 멜로디, 점음표·8분음표 포함)

곡: Twinkle Twinkle Little Star (전래 동요, 퍼블릭 도메인), C장조 4/4, 12마디.
    Ode to Joy (베토벤 교향곡 9번 주제, 퍼블릭 도메인), C장조 4/4, 8마디.
"""

from __future__ import annotations

from pathlib import Path

import pretty_midi

from src.events import NoteEvent, save_midi

TEMPO = 100.0  # BPM -> 12마디 = 48박 = 28.8초

# (음이름, 박 길이) — 4/4, 4분음표 = 1박
_PHRASE_A = [("C5", 1), ("C5", 1), ("G5", 1), ("G5", 1), ("A5", 1), ("A5", 1), ("G5", 2),
             ("F5", 1), ("F5", 1), ("E5", 1), ("E5", 1), ("D5", 1), ("D5", 1), ("C5", 2)]
_PHRASE_B = [("G5", 1), ("G5", 1), ("F5", 1), ("F5", 1), ("E5", 1), ("E5", 1), ("D5", 2)] * 2
MELODY = _PHRASE_A + _PHRASE_B + _PHRASE_A

# 왼손: 마디마다 2분음표 화음 2개
_C = ["C3", "E3", "G3"]
_F = ["F3", "A3", "C4"]
_G = ["G2", "B2", "D3"]  # G7 대신 G 3화음
_CHORDS_A = [_C, _C, _F, _C, _F, _C, _G, _C]
_CHORDS_B = [_C, _F, _C, _G] * 2
CHORDS = _CHORDS_A + _CHORDS_B + _CHORDS_A  # 24개 = 12마디 x 2


def _beats_to_sec(beats: float, tempo: float = TEMPO) -> float:
    return beats * 60.0 / tempo


# Ode to Joy (베토벤 9번 4악장 주제, 퍼블릭 도메인) — 8마디, 점4분+8분 리듬 포함
_ODE_A = [("E4", 1), ("E4", 1), ("F4", 1), ("G4", 1), ("G4", 1), ("F4", 1), ("E4", 1), ("D4", 1),
          ("C4", 1), ("C4", 1), ("D4", 1), ("E4", 1)]
ODE = (_ODE_A + [("E4", 1.5), ("D4", 0.5), ("D4", 2)]
       + _ODE_A + [("D4", 1.5), ("C4", 0.5), ("C4", 2)])


def melody_events(tempo: float = TEMPO, velocity: int = 80, legato: float = 0.95,
                  melody=None) -> list[NoteEvent]:
    """legato: 음 길이 비율 (1.0이면 다음 음과 붙음, 같은 음 반복 시 구분 위해 약간 짧게)."""
    events, t = [], 0.0
    for name, beats in (melody if melody is not None else MELODY):
        events.append(NoteEvent(
            pitch=pretty_midi.note_name_to_number(name),
            onset=_beats_to_sec(t, tempo),
            duration=_beats_to_sec(beats * legato, tempo),
            velocity=velocity,
            track=0,
        ))
        t += beats
    return events


def chord_events(tempo: float = TEMPO, velocity: int = 60, legato: float = 0.95) -> list[NoteEvent]:
    events = []
    for i, chord in enumerate(CHORDS):
        for name in chord:
            events.append(NoteEvent(
                pitch=pretty_midi.note_name_to_number(name),
                onset=_beats_to_sec(i * 2, tempo),
                duration=_beats_to_sec(2 * legato, tempo),
                velocity=velocity,
                track=1,
            ))
    return events


def ode_events(tempo: float = TEMPO, velocity: int = 80, legato: float = 0.95) -> list[NoteEvent]:
    return melody_events(tempo, velocity, legato, melody=ODE)


def songs() -> dict[str, list[NoteEvent]]:
    """실험용 기준 곡 모음 (이름 -> 음표, measure/beat 미포함)."""
    return {
        "twinkle_melody": melody_events(),
        "twinkle_twohand": melody_events() + chord_events(),
        "ode_melody": ode_events(),
    }


def write_fixtures(out_dir: str | Path = "data/midi") -> list[Path]:
    out_dir = Path(out_dir)
    paths = []
    for name, ev in songs().items():
        p = out_dir / f"{name}.mid"
        save_midi(ev, p, tempo=TEMPO)
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# MusicXML 악보 (MIDI 와 별개로 음이름·박 길이 목록에서 직접 생성)
# ---------------------------------------------------------------------------

def _m21_part(items, clef_obj=None, with_tempo=True, chords=False):
    from music21 import chord, clef, meter, note, stream, tempo

    p = stream.Part()
    p.append(clef_obj or clef.TrebleClef())
    p.append(meter.TimeSignature("4/4"))
    if with_tempo:
        p.append(tempo.MetronomeMark(number=TEMPO, referent=note.Note(type="quarter")))
    for x, beats in items:
        p.append(chord.Chord(x, quarterLength=beats) if chords else note.Note(x, quarterLength=beats))
    return p.makeMeasures()


def score_streams() -> dict:
    from music21 import clef, stream

    twinkle_rh = _m21_part(MELODY)
    bass = _m21_part([(c, 2) for c in CHORDS], clef_obj=clef.BassClef(), with_tempo=False, chords=True)
    return {
        "twinkle_melody": stream.Score([_m21_part(MELODY)]),
        "twinkle_twohand": stream.Score([twinkle_rh, bass]),
        "ode_melody": stream.Score([_m21_part(ODE)]),
    }


def write_score_fixtures(out_dir: str | Path = "data/scores") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, s in score_streams().items():
        p = out_dir / f"{name}.musicxml"
        s.write("musicxml", fp=str(p))
        paths.append(p)
    return paths


if __name__ == "__main__":
    for p in write_fixtures() + write_score_fixtures():
        print("wrote", p)
