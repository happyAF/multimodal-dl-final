"""MusicXML 악보 -> 기준 NoteEvent (music21), 악보 렌더링·음표 연결 (Verovio).

처리 규칙
- 붙임줄(tie): 하나의 음표로 합침 (길이 = 합), 시작 음표 위치 기준
- 피아노 여러 성부의 같은 시점·같은 건반은 한 타건으로 읽음
- 화음: 구성음마다 NoteEvent 1개
- 꾸밈음(grace note): 제외 (박 위치가 정해지지 않음)
- 쉼표, 무음정 타악기: 제외
- 반복 기호: 기본은 펼치지 않음 (expand_repeats=True 로 펼칠 수 있으나 그 경우 Verovio 연결은 지원 안 함)
- 템포: 악보의 메트로놈 표시를 따라 초 단위로 환산, 없으면 default_bpm
- 박 위치: 마디 시작 기준 4분음표 단위 (1부터). 못갖춘마디(pickup)는 마디 번호 0, 실제 박 위치로 표기
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

from music21 import chord as m21chord
from music21 import converter, instrument, note as m21note, stream, tempo as m21tempo
from music21.common import opFrac

from src.events import NoteEvent, assign_ids, sort_events

SCORE_SUFFIXES = {".musicxml", ".xml", ".mxl", ".mei", ".krn"}


def is_score_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SCORE_SUFFIXES


# ---------------------------------------------------------------------------
# 템포: 4분음표 위치 -> 초
# ---------------------------------------------------------------------------

@dataclass
class TempoMap:
    """구간별 일정 템포. segments: [(시작 qpos, BPM(4분음표 기준))...]"""
    segments: list[tuple[float, float]]

    def seconds(self, q: float) -> float:
        t = 0.0
        for i, (q0, bpm) in enumerate(self.segments):
            q1 = self.segments[i + 1][0] if i + 1 < len(self.segments) else float("inf")
            if q <= q0:
                break
            t += (min(q, q1) - q0) * 60.0 / bpm
            if q <= q1:
                break
        return t

    @classmethod
    def from_score(cls, s: stream.Stream, default_bpm: float) -> "TempoMap":
        segs = []
        try:
            for start, _end, mm in s.metronomeMarkBoundaries():
                bpm = mm.getQuarterBPM() if mm is not None else None
                segs.append((float(start), float(bpm) if bpm else default_bpm))
        except Exception:
            segs = []
        # 악보에 템포 표시가 하나도 없으면 music21 이 기본 120 을 넣으므로 실제 표시 유무를 확인
        has_mark = any(True for _ in s.recurse().getElementsByClass(m21tempo.MetronomeMark))
        if not segs or not has_mark:
            segs = [(0.0, default_bpm)]
        merged = []
        for q0, bpm in sorted(segs):
            if merged and abs(merged[-1][0] - q0) < 1e-9:
                merged[-1] = (q0, bpm)
            elif not merged or merged[-1][1] != bpm:
                merged.append((q0, bpm))
        if merged[0][0] > 0:
            merged.insert(0, (0.0, merged[0][1]))
        return cls(merged)


# ---------------------------------------------------------------------------
# MusicXML -> NoteEvent
# ---------------------------------------------------------------------------

@dataclass
class ScoreData:
    path: Path | None
    score: stream.Score
    events: list[NoteEvent]
    tempo_map: TempoMap
    part_names: list[str] = field(default_factory=list)
    skipped_grace: int = 0


def _parts(s: stream.Stream) -> list[stream.Stream]:
    parts = list(s.parts) if hasattr(s, "parts") and len(s.parts) else []
    return parts or [s]


def events_from_score(
    s: stream.Stream,
    default_bpm: float = 120.0,
    expand_repeats: bool = False,
    parts: Sequence[int] | None = None,
) -> tuple[list[NoteEvent], TempoMap, int]:
    tmap = TempoMap.from_score(s, default_bpm)
    events: list[NoteEvent] = []
    piano_keys = {}
    skipped_grace = 0
    for track, part in enumerate(_parts(s)):
        if parts is not None and track not in parts:
            continue
        inst = part.getInstrument(returnDefault=False)
        is_piano = isinstance(inst, instrument.Piano)
        # MusicXML grand staves are separate PartStaff streams with one source part ID.
        keyboard = ("part", track)
        if is_piano and isinstance(part, stream.PartStaff) and inst.partId:
            keyboard = ("staff", inst.partId)
        if expand_repeats:
            part = part.expandRepeats()
        pending = defaultdict(dict)
        attacks: list[NoteEvent] = []
        measures = list(part.getElementsByClass(stream.Measure))
        if not measures:  # 마디 구조가 없는 스트림
            measures = [part]
        for m in measures:
            m_off = m.getOffsetBySite(part) if m is not part else 0
            pad = float(getattr(m, "paddingLeft", 0.0) or 0.0)
            mnum = getattr(m, "number", None)
            for n in m.recurse().notes:
                if n.duration.isGrace:
                    skipped_grace += 1
                    continue
                if isinstance(n, m21note.Note):
                    tones = [n]
                elif isinstance(n, m21chord.Chord):
                    tones = n.notes
                else:
                    continue
                voice = n.activeSite.id if isinstance(n.activeSite, stream.Voice) else None
                q_in = n.getOffsetInHierarchy(m)
                q = opFrac(m_off + q_in)
                q_end = opFrac(q + n.duration.quarterLength)
                on, off = tmap.seconds(float(q)), tmap.seconds(float(q_end))
                for tone in tones:
                    pitch = int(tone.pitch.midi)
                    tie = tone.tie.type if tone.tie else None
                    idx = None
                    if tie in ("continue", "stop"):
                        sources = pending.get((q, pitch), {})
                        if voice in sources:
                            idx = sources.pop(voice)
                        elif len(sources) == 1:
                            # Some measures omit voice IDs or move a tied note to another voice.
                            idx = sources.popitem()[1]
                    if idx is None:
                        idx = len(attacks)
                        attacks.append(NoteEvent(
                            pitch=pitch, onset=on, duration=off - on, velocity=None,
                            measure=mnum, beat=round(float(q_in) + pad + 1, 4), track=track,
                            qpos=round(float(q), 4),
                        ))
                    else:
                        start = attacks[idx]
                        attacks[idx] = replace(start, duration=off - start.onset)
                    if tie in ("start", "continue"):
                        pending[q_end, pitch][voice] = idx
        for attack in attacks:
            if is_piano:
                key = (keyboard, attack.onset, attack.pitch)
                if key in piano_keys:
                    idx = piano_keys[key]
                    if attack.duration > events[idx].duration:
                        events[idx] = replace(events[idx], duration=attack.duration)
                    continue
                piano_keys[key] = len(events)
            events.append(attack)
    return assign_ids(sort_events(events), prefix="r"), tmap, skipped_grace


def load_score(
    path_or_stream,
    default_bpm: float = 120.0,
    expand_repeats: bool = False,
    parts: Sequence[int] | None = None,
    measures: tuple[int, int] | None = None,
) -> ScoreData:
    """measures=(시작, 끝) 이면 그 마디 범위(양끝 포함)의 음표만 기준으로 사용 (곡 일부만 연주할 때).
    시각·qpos 는 원곡 기준 그대로 둔다 (정렬이 시작 위치 차이를 흡수, Verovio 연결도 원곡 위치 사용)."""
    if isinstance(path_or_stream, stream.Stream):
        s, path = path_or_stream, None
    else:
        path = Path(path_or_stream)
        s = converter.parse(str(path))
    events, tmap, grace = events_from_score(s, default_bpm, expand_repeats, parts)
    if measures is not None:
        lo, hi = measures
        events = assign_ids([e for e in events if e.measure is not None and lo <= e.measure <= hi], prefix="r")
    names = [getattr(p, "partName", None) or f"part{i}" for i, p in enumerate(_parts(s))]
    return ScoreData(path, s, events, tmap, names, grace)


PASS_SEP = "."


def unroll(events: Sequence[NoteEvent], sections: Sequence[tuple[int, int]]) -> list[NoteEvent]:
    """마디 구간을 순서대로 이어 붙여 실제 연주 순서의 기준 음표를 만든다 (도돌이표 펼치기).

    예: sections=[(1, 15), (1, 15), (16, 38), (16, 38)]  ->  A A B B
    - id 는 "<구간 번호>.<원래 id>" (예: "1.r12" = 두 번째 구간의 r12). source_id() 로 원래 id 복원
    - onset / qpos 는 구간을 이어 붙인 시간축, measure / beat 는 원래 마디 번호 유지
    - 구간 길이는 '다음 마디의 시작 - 구간 첫 음' (마지막 마디면 구간 마지막 음의 끝)
    """
    out: list[NoteEvent] = []
    t = q = 0.0
    for k, (a, b) in enumerate(sections):
        ev = [e for e in events if e.measure is not None and a <= e.measure <= b]
        if not ev:
            raise ValueError(f"구간 {a}~{b} 마디에 음표가 없음")
        t0 = min(e.onset for e in ev)
        q0 = min(e.qpos for e in ev)
        nxt = [e for e in events if e.measure == b + 1]
        for e in ev:
            out.append(replace(e, id=f"{k}{PASS_SEP}{e.id}", onset=e.onset - t0 + t, qpos=e.qpos - q0 + q))
        if nxt:
            t += min(e.onset for e in nxt) - t0
            q += min(e.qpos for e in nxt) - q0
        else:
            t += max(e.offset for e in ev) - t0
            q += max(e.qpos for e in ev) - q0 + 1.0
    return sorted(out, key=lambda e: (e.onset, e.pitch))


def source_id(event_id: str) -> str:
    """unroll 로 만든 id -> 원래 악보 음표 id ("1.r12" -> "r12")."""
    return event_id.split(PASS_SEP, 1)[1] if PASS_SEP in event_id else event_id


def load_reference(path: str | Path, measures: tuple[int, int] | None = None,
                   sections: Sequence[tuple[int, int]] | None = None, **kwargs) -> list[NoteEvent]:
    """기준 파일을 확장자에 따라 MIDI 또는 악보로 읽음.
    measures=(시작, 끝): 마디 범위 선택 / sections=[(시작, 끝), ...]: 구간을 이어 붙임 (도돌이표 펼치기)."""
    from src.events import load_midi
    if is_score_file(path):
        events = load_score(path, measures=measures, **kwargs).events
    else:
        events = load_midi(path)
        if measures is not None:
            events = [e for e in events if e.measure is not None and measures[0] <= e.measure <= measures[1]]
        events = assign_ids(events, prefix="r")
    return unroll(events, sections) if sections else events


# ---------------------------------------------------------------------------
# Verovio 렌더링 + NoteEvent 연결
# ---------------------------------------------------------------------------

DEFAULT_VRV_OPTIONS = {
    "pageWidth": 2100,
    "pageHeight": 2970,
    "scale": 40,
    "adjustPageHeight": True,
    "header": "none",
    "footer": "none",
    "xmlIdSeed": 1,          # id 를 실행할 때마다 같게
    "svgViewBox": True,      # 브라우저 폭에 맞춰 크기 조절 가능
}


class ScoreRenderer:
    """Verovio 로 악보를 SVG 로 그리고, NoteEvent <-> SVG 음표 요소(id)를 연결한다.

    연결 방법: Verovio timemap 의 (qstamp, 음표 id) 와 각 id 의 MIDI 음높이를 이용해
    NoteEvent 의 (qpos, pitch) 와 맞춘다.
    """

    def __init__(self, path: str | Path | None = None, data: str | None = None, options: dict | None = None,
                 measures: tuple[int, int] | None = None):
        """measures=(시작, 끝): 그 마디 범위만 그림 (timemap 위치는 원곡 기준 유지)."""
        import verovio

        self.tk = verovio.toolkit()
        self.tk.setOptions({**DEFAULT_VRV_OPTIONS, **(options or {})})
        ok = self.tk.loadData(data) if data is not None else self.tk.loadFile(str(path))
        if not ok:
            raise ValueError(f"Verovio 가 악보를 읽지 못했습니다: {path}")
        if measures is not None:
            self.tk.select({"measureRange": f"{measures[0]}-{measures[1]}"})
            self.tk.redoLayout()
        self._timemap = self.tk.renderToTimemap()
        self._notes = self._collect_notes()

    def _collect_notes(self) -> list[tuple[float, int, str]]:
        out = []
        for entry in self._timemap:
            q = float(entry.get("qstamp", 0.0))
            for nid in entry.get("on", []):
                midi = self.tk.getMIDIValuesForElement(nid)
                if midi and "pitch" in midi:
                    out.append((q, int(midi["pitch"]), nid))
        return out

    @property
    def page_count(self) -> int:
        return self.tk.getPageCount()

    def link(self, events: Sequence[NoteEvent], q_tol: float = 1e-3) -> dict[str, str]:
        """NoteEvent.id -> Verovio 음표 id. 같은 (위치, 음높이) 가 여럿이면 순서대로 짝지음."""
        pool: dict[tuple[float, int], list[str]] = defaultdict(list)
        for q, p, nid in self._notes:
            pool[(round(q / q_tol) * q_tol, p)].append(nid)
        mapping = {}
        for e in sort_events(events):
            if e.qpos is None or e.id is None:
                continue
            key = (round(e.qpos / q_tol) * q_tol, e.pitch)
            if pool.get(key):
                mapping[e.id] = pool[key].pop(0)
        return mapping

    def svg_pages(self, styles: str = "") -> list[str]:
        pages = [self.tk.renderToSVG(i) for i in range(1, self.page_count + 1)]
        return [inject_style(p, styles) for p in pages] if styles else pages


def highlight_css(colors: dict[str, str]) -> str:
    """Verovio 음표 id -> 색. 음표 머리·기둥·꼬리·임시표까지 같은 색으로."""
    rules = [f"g#{nid}, g#{nid} * {{ fill: {c}; stroke: {c}; color: {c}; }}" for nid, c in colors.items()]
    return "\n".join(rules)


def inject_style(svg: str, css: str) -> str:
    m = re.search(r"<svg\b[^>]*>", svg)
    if not m:
        return svg
    return svg[: m.end()] + f"<style>{css}</style>" + svg[m.end():]
