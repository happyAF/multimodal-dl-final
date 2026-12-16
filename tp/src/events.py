"""공통 음표 이벤트 표현 (NoteEvent) 과 MIDI <-> NoteEvent 변환.

악보(MusicXML)와 연주(오디오 전사 결과 MIDI)를 모두 이 형식으로 바꾼 뒤
정렬·매칭·오류 판정을 수행한다.

시간 단위 규칙
- onset / duration 은 항상 **초(second)** 단위.
- 악보 쪽은 템포 정보로 초 단위로 환산하고, 박 위치는 measure / beat 필드로 따로 보존한다.
  (연주 템포가 악보와 달라도 정렬 단계(DTW)에서 흡수한다.)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import pretty_midi


@dataclass(frozen=True)
class NoteEvent:
    pitch: int                    # MIDI note number (60 = C4)
    onset: float                  # 시작 시각 [s]
    duration: float               # 길이 [s]
    velocity: int | None = None   # 세기 (악보 쪽은 None 가능)
    measure: int | None = None    # 마디 번호 (1부터)
    beat: float | None = None     # 마디 내 박 위치 (1부터, 4분음표 단위, 소수 가능)
    track: int = 0                # 파트/손 구분 (MIDI instrument index)
    id: str | None = None         # 고유 id (악보 렌더링 요소와 연결할 때 사용)
    qpos: float | None = None     # 곡 시작부터의 위치 (4분음표 단위). 악보 렌더링(Verovio)과 연결할 때 사용

    @property
    def offset(self) -> float:
        return self.onset + self.duration

    @property
    def name(self) -> str:
        return pretty_midi.note_number_to_name(self.pitch)


# ---------------------------------------------------------------------------
# MIDI -> NoteEvent
# ---------------------------------------------------------------------------

def sort_events(events: Iterable[NoteEvent]) -> list[NoteEvent]:
    """onset, pitch 순으로 정렬."""
    return sorted(events, key=lambda e: (e.onset, e.pitch, e.track))


def assign_ids(events: Sequence[NoteEvent], prefix: str = "n") -> list[NoteEvent]:
    """정렬된 순서대로 id 부여 (n0, n1, ...)."""
    return [replace(e, id=f"{prefix}{i}") for i, e in enumerate(events)]


def events_from_pretty_midi(
    pm: pretty_midi.PrettyMIDI,
    include_drums: bool = False,
    annotate: bool = True,
) -> list[NoteEvent]:
    events = []
    for track, inst in enumerate(pm.instruments):
        if inst.is_drum and not include_drums:
            continue
        for n in inst.notes:
            events.append(
                NoteEvent(
                    pitch=n.pitch,
                    onset=float(n.start),
                    duration=float(n.end - n.start),
                    velocity=n.velocity,
                    track=track,
                )
            )
    events = sort_events(events)
    if annotate:
        events = annotate_measures(events, pm)
    return assign_ids(events)


def load_midi(path: str | Path, include_drums: bool = False, annotate: bool = True) -> list[NoteEvent]:
    """MIDI 파일을 NoteEvent 리스트로 읽는다.

    annotate=True 이면 MIDI의 템포/박자표 정보로 measure, beat 를 채운다.
    (연주 녹음 전사 결과처럼 박자 정보가 의미 없는 MIDI는 annotate=False 권장)
    """
    pm = pretty_midi.PrettyMIDI(str(path))
    return events_from_pretty_midi(pm, include_drums=include_drums, annotate=annotate)


def annotate_measures(events: Sequence[NoteEvent], pm: pretty_midi.PrettyMIDI) -> list[NoteEvent]:
    """MIDI 템포·박자표를 이용해 각 음표의 마디 번호와 마디 내 박 위치를 계산.

    박자표 변경을 지원한다. 박 위치는 4분음표 단위(1부터)로 표기한다.
    """
    res = pm.resolution
    ts_changes = sorted(pm.time_signature_changes, key=lambda t: t.time)
    if not ts_changes:
        ts_changes = [pretty_midi.TimeSignature(4, 4, 0.0)]

    # 박자표 구간별 (시작 tick, 마디당 tick, 시작 마디 번호)
    segments = []
    measure_start = 1
    for i, ts in enumerate(ts_changes):
        start_tick = pm.time_to_tick(ts.time) if ts.time > 0 else 0
        ticks_per_measure = res * ts.numerator * 4 / ts.denominator
        if i > 0:
            prev_start, prev_tpm, prev_m = segments[-1]
            measure_start = prev_m + math.ceil((start_tick - prev_start) / prev_tpm - 1e-9)
        segments.append((start_tick, ticks_per_measure, measure_start))

    out = []
    for e in events:
        tick = pm.time_to_tick(e.onset)
        seg = segments[0]
        for s in segments:
            if tick >= s[0]:
                seg = s
        start_tick, tpm, m0 = seg
        rel = (tick - start_tick) / tpm
        m_idx = math.floor(rel + 1e-9)
        beat = (rel - m_idx) * tpm / res + 1.0
        out.append(replace(e, measure=m0 + m_idx, beat=round(beat, 4), qpos=round(tick / res, 4)))
    return out


# ---------------------------------------------------------------------------
# NoteEvent -> MIDI
# ---------------------------------------------------------------------------

def events_to_pretty_midi(
    events: Sequence[NoteEvent],
    tempo: float = 120.0,
    time_signature: tuple[int, int] = (4, 4),
    program: int = 0,
) -> pretty_midi.PrettyMIDI:
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(*time_signature, 0.0))
    tracks = sorted({e.track for e in events}) or [0]
    insts = {t: pretty_midi.Instrument(program=program, name=f"track{t}") for t in tracks}
    for e in events:
        insts[e.track].notes.append(
            pretty_midi.Note(
                velocity=e.velocity if e.velocity is not None else 80,
                pitch=e.pitch,
                start=e.onset,
                end=e.onset + e.duration,
            )
        )
    pm.instruments.extend(insts[t] for t in tracks)
    return pm


def save_midi(events: Sequence[NoteEvent], path: str | Path, **kwargs) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    events_to_pretty_midi(events, **kwargs).write(str(path))


# ---------------------------------------------------------------------------
# 유틸리티
# ---------------------------------------------------------------------------

def group_onsets(events: Sequence[NoteEvent], tol: float = 0.03) -> list[list[NoteEvent]]:
    """거의 같은 시각(±tol 초)에 시작하는 음표들을 하나의 onset 그룹(화음)으로 묶는다.

    그룹 판정은 그룹의 첫 음표 onset 기준 (연쇄적으로 늘어지지 않도록).
    """
    groups: list[list[NoteEvent]] = []
    for e in sort_events(events):
        if groups and e.onset - groups[-1][0].onset <= tol:
            groups[-1].append(e)
        else:
            groups.append([e])
    return groups


def to_dataframe(events: Sequence[NoteEvent]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(e) for e in events])
    if not df.empty:
        df.insert(1, "name", [e.name for e in events])
    return df
