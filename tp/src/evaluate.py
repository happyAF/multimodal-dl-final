"""검출 결과 vs 정답 라벨 평가.

세 가지 수준으로 Precision / Recall / F1 을 계산한다 (여러 케이스는 TP/FP/FN 합산 = micro 평균).
- type    : 오류 유형까지 맞아야 정답. 키 = (유형, 음표 id)  [pitch/missing/early/late 는 기준 id, extra 는 연주 id]
- note    : 유형 무관, "이 음표에 오류가 있다"만 맞으면 정답. 키 = 음표 id
- measure : 마디 단위 위치 정확도. 키 = 오류가 있는 마디 번호
"""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

from src.errors import ERROR_KINDS, NoteResult
from src.synth import Label


def _key(kind: str, ref_id, perf_id):
    return (kind, perf_id) if kind == "extra" else (kind, ref_id)


def _note_key(kind: str, ref_id, perf_id):
    return ("perf", perf_id) if kind == "extra" else ("ref", ref_id)


def pred_sets(results: Sequence[NoteResult]):
    typed, notes, measures = set(), set(), set()
    for x in results:
        if x.kind == "correct":
            continue
        rid = x.ref.id if x.ref else None
        pid = x.perf.id if x.perf else None
        typed.add(_key(x.kind, rid, pid))
        notes.add(_note_key(x.kind, rid, pid))
        measures.add(x.measure)
    return typed, notes, measures


def truth_sets(labels: Sequence[Label]):
    typed = {_key(l.kind, l.ref_id, l.perf_id) for l in labels}
    notes = {_note_key(l.kind, l.ref_id, l.perf_id) for l in labels}
    measures = {l.measure for l in labels}
    return typed, notes, measures


def case_counts(results: Sequence[NoteResult], labels: Sequence[Label]) -> list[dict]:
    """한 케이스의 수준·유형별 TP/FP/FN."""
    p_typed, p_notes, p_meas = pred_sets(results)
    t_typed, t_notes, t_meas = truth_sets(labels)
    rows = []
    for kind in ERROR_KINDS:
        p = {k for k in p_typed if k[0] == kind}
        t = {k for k in t_typed if k[0] == kind}
        rows.append({"level": "type", "kind": kind, "tp": len(p & t), "fp": len(p - t), "fn": len(t - p)})
    rows.append({"level": "type", "kind": "all", "tp": len(p_typed & t_typed),
                 "fp": len(p_typed - t_typed), "fn": len(t_typed - p_typed)})
    rows.append({"level": "note", "kind": "all", "tp": len(p_notes & t_notes),
                 "fp": len(p_notes - t_notes), "fn": len(t_notes - p_notes)})
    rows.append({"level": "measure", "kind": "all", "tp": len(p_meas & t_meas),
                 "fp": len(p_meas - t_meas), "fn": len(t_meas - p_meas)})
    return rows


def confusion_rows(results: Sequence[NoteResult], labels: Sequence[Label]) -> list[dict]:
    """음표별 (정답 유형, 예측 유형) 쌍.

    - 기준 음표: 정답 = 라벨 유형(없으면 correct), 예측 = 그 기준 음표가 들어간 결과의 유형
    - 추가(extra) 정답 음표: 예측 = 그 연주 음표가 들어간 결과의 유형
      (예: 누락 + 추가가 근처에서 같이 생기면 pitch 로 합쳐질 수 있음)
    """
    truth_ref = {l.ref_id: l.kind for l in labels if l.ref_id is not None}
    truth_extra = {l.perf_id for l in labels if l.kind == "extra"}
    rows = []
    for x in results:
        if x.ref is not None:
            rows.append({"truth": truth_ref.get(x.ref.id, "correct"), "pred": x.kind})
        if x.perf is not None and x.perf.id in truth_extra:
            rows.append({"truth": "extra", "pred": x.kind})
    return rows


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if tp else (0.0 if (fp or fn) else float("nan"))
    return p, r, f


def aggregate(df: pd.DataFrame, by: Iterable[str]) -> pd.DataFrame:
    """case_counts 행들을 by 열로 묶어 TP/FP/FN 합산 후 P/R/F1 계산."""
    g = df.groupby(list(by), sort=False)[["tp", "fp", "fn"]].sum().reset_index()
    scores = g.apply(lambda r: prf(r.tp, r.fp, r.fn), axis=1, result_type="expand")
    g[["precision", "recall", "f1"]] = scores.round(4)
    return g
