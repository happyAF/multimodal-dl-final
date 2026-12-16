"""기준 MIDI vs 연주 MIDI 비교 파이프라인 + CLI.

사용법:
  uv run python -m src.compare REF PERF.mid [--method dtw|baseline] [--out result.csv]
  REF: 기준 MIDI(.mid) 또는 악보(.musicxml / .xml / .mxl)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.align import TimeMap, baseline_pairs, dtw_align
from src.errors import NoteResult, classify, count_kinds, summarize_by_measure, to_dataframe
from src.events import NoteEvent, load_midi
from src.match import hungarian_pairs
from src.score import load_reference


@dataclass
class CompareResult:
    method: str
    results: list[NoteResult]
    time_map: TimeMap

    @property
    def counts(self) -> dict[str, int]:
        return count_kinds(self.results)

    def table(self) -> pd.DataFrame:
        return to_dataframe(self.results)

    def by_measure(self) -> pd.DataFrame:
        return summarize_by_measure(self.results)


def compare(
    ref: Sequence[NoteEvent],
    perf: Sequence[NoteEvent],
    method: str = "dtw",
    timing_tol: float = 0.12,
    max_dt: float = 0.4,
    pitch_penalty: float = 0.3,
    unmatched_cost: float = 0.5,
    half_window: int = 4,
    relative_max_dt: bool = True,
    relative_tol: bool = False,
    time_map: TimeMap | None = None,
    min_velocity: int = 0,
    free_final_timing: bool = False,
    interval_penalty: float = 0.6,
) -> CompareResult:
    """time_map 을 주면 정렬 단계를 건너뛴다 (파라미터 실험에서 DTW 결과 재사용용).

    실제 녹음용 옵션 (실험 3, 기본값은 꺼짐 -> 실험 1·2 결과 재현 유지)
    - min_velocity: 이 값보다 약한 연주 음표는 버림 (전사가 만든 아주 약한 허위음 제거)
    - free_final_timing: 곡의 마지막 음(들)은 빠름/늦음 판정 안 함 (곡 끝 리타르단도)

    기본값은 실험 1b(파라미터 민감도) 결과로 정함:
    max_dt 0.3 -> 0.4 + 템포 비례, timing_tol 0.1 -> 0.12 (연주 흔들림이 클 때 오검출 감소).
    interval_penalty 0 -> 0.6 은 실험 4(오류 원인 분석) 결과: 멀리 떨어진 음끼리 '음정 오류'로 짝짓는 병합 감소.
    """
    if min_velocity > 0:
        perf = [e for e in perf if e.velocity >= min_velocity]
    if method == "baseline":
        tmap = time_map or TimeMap.linear(ref, perf)
        pairs = baseline_pairs(ref, perf)
    elif method == "dtw":
        tmap = time_map or dtw_align(ref, perf, half_window=half_window).time_map
        pairs = hungarian_pairs(ref, perf, tmap, max_dt=max_dt, pitch_penalty=pitch_penalty,
                                unmatched_cost=unmatched_cost, relative_max_dt=relative_max_dt,
                                interval_penalty=interval_penalty)
    else:
        raise ValueError(f"unknown method: {method}")
    results = classify(pairs, tmap, ref, timing_tol=timing_tol, relative_tol=relative_tol)
    if free_final_timing and ref:
        last = max(e.onset for e in ref)
        results = [replace(x, kind="correct") if x.kind in ("early", "late") and x.ref is not None
                   and abs(x.ref.onset - last) < 1e-6 else x for x in results]
    return CompareResult(method, results, tmap)


def main(argv=None):
    ap = argparse.ArgumentParser(description="기준 악보/MIDI와 연주 MIDI를 비교해 연주 오류를 검출")
    ap.add_argument("ref", type=Path)
    ap.add_argument("perf", type=Path)
    ap.add_argument("--method", choices=["dtw", "baseline"], default="dtw")
    ap.add_argument("--timing-tol", type=float, default=0.12, help="타이밍 허용 오차 [s]")
    ap.add_argument("--measures", type=int, nargs=2, metavar=("START", "END"),
                    help="기준 악보에서 이 마디 범위만 사용 (곡 일부만 연주했을 때)")
    ap.add_argument("--sections", type=int, nargs="+", metavar="M",
                    help="도돌이표 펼치기: 마디 구간을 순서대로 (예: --sections 1 15 1 15 16 38 16 38)")
    ap.add_argument("--min-velocity", type=int, default=10, help="이보다 약한 연주 음표는 버림 (전사 허위음 제거)")
    ap.add_argument("--strict-final", action="store_true", help="마지막 음도 빠름/늦음 판정 (기본: 판정 안 함)")
    ap.add_argument("--out", type=Path, help="음표별 결과 CSV 저장 경로")
    args = ap.parse_args(argv)

    sections = None
    if args.sections:
        if len(args.sections) % 2:
            ap.error("--sections 는 (시작, 끝) 쌍으로")
        sections = list(zip(args.sections[::2], args.sections[1::2]))
    ref = load_reference(args.ref, measures=tuple(args.measures) if args.measures else None, sections=sections)
    perf = load_midi(args.perf, annotate=False)
    res = compare(ref, perf, method=args.method, timing_tol=args.timing_tol,
                  min_velocity=args.min_velocity, free_final_timing=not args.strict_final)

    print(f"[{res.method}] ref {len(ref)} notes, perf {len(perf)} notes")
    print("counts:", res.counts)
    errors = res.table().query("kind != 'correct'")
    print("\n오류 목록:" if len(errors) else "\n오류 없음")
    if len(errors):
        print(errors.to_string(index=False))
    print("\n마디별 요약:")
    print(res.by_measure().to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        res.table().to_csv(args.out, index=False, encoding="utf-8-sig")
        print("\nsaved", args.out)


if __name__ == "__main__":
    main()
