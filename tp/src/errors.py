"""매칭 결과 -> 음표별 오류 판정 및 마디별 요약.

오류 유형 (kind)
- correct : 음높이 같고 |타이밍 편차| <= timing_tol
- early   : 음높이 같고 편차 < -timing_tol (빨리 침)
- late    : 음높이 같고 편차 >  timing_tol (늦게 침)
- pitch   : 짝지어졌으나 음높이 다름 (타이밍 편차도 함께 기록)
- missing : 기준 음표에 대응하는 연주 음표 없음
- extra   : 연주 음표에 대응하는 기준 음표 없음
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from src.align import TimeMap
from src.events import NoteEvent

KINDS = ["correct", "pitch", "missing", "extra", "early", "late"]
ERROR_KINDS = [k for k in KINDS if k != "correct"]


@dataclass(frozen=True)
class NoteResult:
    kind: str
    ref: NoteEvent | None
    perf: NoteEvent | None
    deviation: float | None   # 연주 onset - 기대 onset [s]
    measure: int | None
    beat: float | None
    ref_time: float           # 기준 시간축 위치 (정렬·표시용)


def classify(
    pairs: Sequence[tuple[NoteEvent | None, NoteEvent | None]],
    time_map: TimeMap,
    ref_events: Sequence[NoteEvent],
    timing_tol: float = 0.1,
    relative_tol: bool = False,
) -> list[NoteResult]:
    """relative_tol=True 이면 timing_tol 을 기준 시간축 초로 보고 국소 템포 배율을 곱해 적용
    (느리게 치면 허용 오차도 같이 커짐)."""
    ref_sorted = sorted(ref_events, key=lambda e: e.onset)
    ref_onsets = [e.onset for e in ref_sorted]

    def locate(ref_t: float) -> tuple[int | None, float | None]:
        """기준 시각 -> 그 시각 직전(또는 같은) 기준 음표의 마디."""
        k = bisect.bisect_right(ref_onsets, ref_t + 1e-6) - 1
        if k < 0:
            return (ref_sorted[0].measure if ref_sorted else None), None
        return ref_sorted[k].measure, None

    results = []
    for r, p in pairs:
        if r is not None and p is not None:
            dev = float(p.onset - time_map(r.onset))
            tol = timing_tol * float(time_map.slope(r.onset)) if relative_tol else timing_tol
            if r.pitch != p.pitch:
                kind = "pitch"
            elif dev > tol:
                kind = "late"
            elif dev < -tol:
                kind = "early"
            else:
                kind = "correct"
            results.append(NoteResult(kind, r, p, dev, r.measure, r.beat, r.onset))
        elif r is not None:
            results.append(NoteResult("missing", r, None, None, r.measure, r.beat, r.onset))
        elif p is not None:
            ref_t = float(time_map.inverse(p.onset))
            measure, beat = locate(ref_t)
            results.append(NoteResult("extra", None, p, None, measure, beat, ref_t))

    results.sort(key=lambda x: (x.ref_time, (x.ref or x.perf).pitch))
    return results


def to_dataframe(results: Sequence[NoteResult]) -> pd.DataFrame:
    rows = []
    for x in results:
        rows.append({
            "kind": x.kind,
            "measure": x.measure,
            "beat": x.beat,
            "ref_id": x.ref.id if x.ref else None,
            "ref_pitch": x.ref.name if x.ref else None,
            "ref_onset": round(x.ref.onset, 4) if x.ref else None,
            "perf_id": x.perf.id if x.perf else None,
            "perf_pitch": x.perf.name if x.perf else None,
            "perf_onset": round(x.perf.onset, 4) if x.perf else None,
            "deviation_ms": round(x.deviation * 1000, 1) if x.deviation is not None else None,
        })
    return pd.DataFrame(rows)


def count_kinds(results: Sequence[NoteResult]) -> dict[str, int]:
    counts = {k: 0 for k in KINDS}
    for x in results:
        counts[x.kind] += 1
    return counts


def summarize_by_measure(results: Sequence[NoteResult]) -> pd.DataFrame:
    df = to_dataframe(results)
    if df.empty:
        return pd.DataFrame(columns=["measure", *KINDS, "errors", "mean_abs_dev_ms"])
    table = pd.crosstab(df["measure"], df["kind"]).reindex(columns=KINDS, fill_value=0)
    table["errors"] = table[ERROR_KINDS].sum(axis=1)
    table["mean_abs_dev_ms"] = df.groupby("measure")["deviation_ms"].apply(lambda s: s.abs().mean()).round(1)
    return table.reset_index()
