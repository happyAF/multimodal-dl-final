"""시간 맵이 주어졌을 때 기준 음표 <-> 연주 음표 1:1 매칭 (헝가리안 알고리즘).

비용
- 짝지음: |연주 onset - 기대 onset| (+ 음높이가 다르면 pitch_penalty)
- 짝 없음(누락 또는 추가): 음표 1개당 unmatched_cost
  -> 음높이가 다른 두 음표를 "음정 오류"로 짝지을지, "누락 + 추가"로 볼지를
     d + pitch_penalty < 2 * unmatched_cost 인지로 결정하게 된다.
- |d| > max_dt 인 짝은 금지.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.align import TimeMap
from src.events import NoteEvent

_BIG = 1e6


def hungarian_pairs(
    ref: Sequence[NoteEvent],
    perf: Sequence[NoteEvent],
    time_map: TimeMap,
    max_dt: float = 0.3,
    pitch_penalty: float = 0.3,
    unmatched_cost: float = 0.5,
    relative_max_dt: bool = False,
    interval_penalty: float = 0.0,
    free_interval: int = 2,
) -> list[tuple[NoteEvent | None, NoteEvent | None]]:
    """relative_max_dt=True 이면 max_dt 를 기준 시간축 초로 보고 국소 템포 배율을 곱해 적용.

    interval_penalty: 음높이 차가 free_interval 반음을 넘으면 넘는 만큼 비용 추가
      (|차| - free_interval) / 10 * interval_penalty  (최대 10반음분)
      -> 실제 틀린 음은 대부분 옆 건반(1~2반음). 멀리 떨어진 두 음을 '음정 오류'로 짝짓지 않게 함
    """
    n, m = len(ref), len(perf)
    if n == 0 or m == 0:
        return [(r, None) for r in ref] + [(None, p) for p in perf]

    ref_on = np.array([e.onset for e in ref])
    expected = time_map(ref_on)
    actual = np.array([e.onset for e in perf])
    d = np.abs(actual[None, :] - expected[:, None])
    same = np.array([e.pitch for e in ref])[:, None] == np.array([e.pitch for e in perf])[None, :]
    dp = np.abs(np.array([e.pitch for e in ref])[:, None] - np.array([e.pitch for e in perf])[None, :])
    C = d + np.where(same, 0.0, pitch_penalty)
    if interval_penalty:
        C = C + interval_penalty * np.clip(dp - free_interval, 0, 10) / 10
    limit = max_dt * time_map.slope(ref_on) if relative_max_dt else np.full(n, max_dt)
    C[d > limit[:, None]] = _BIG

    # (n+m) x (m+n) 확장 행렬: 오른쪽 위 = 기준 음표 누락, 왼쪽 아래 = 연주 음표 추가
    full = np.full((n + m, m + n), _BIG)
    full[:n, :m] = C
    full[np.arange(n), m + np.arange(n)] = unmatched_cost
    full[n + np.arange(m), np.arange(m)] = unmatched_cost
    full[n:, m:] = 0.0

    rows, cols = linear_sum_assignment(full)
    pairs: list[tuple[NoteEvent | None, NoteEvent | None]] = []
    matched_perf = set()
    for r, c in zip(rows, cols):
        if r < n and c < m and C[r, c] < _BIG:
            pairs.append((ref[r], perf[c]))
            matched_perf.add(c)
        elif r < n:
            pairs.append((ref[r], None))
    pairs.extend((None, perf[c]) for c in range(m) if c not in matched_perf)
    return pairs
