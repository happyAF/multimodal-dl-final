"""악보(기준) 음표열과 연주 음표열의 시간 정렬.

두 가지 방법을 제공한다.
- baseline : 순서 기반. i번째 기준 음표 <-> i번째 연주 음표. 시간축은 처음·끝 onset으로 선형 보정.
- dtw      : onset 그룹(화음) 단위 DTW로 대응점을 찾고, 대응점들을 국소 robust 회귀로 평활화해
             "기준 시각 -> 기대 연주 시각" 시간 맵(TimeMap)을 만든다.

시간 맵을 평활화하는 이유: DTW 대응점을 그대로 이으면 늦게/빨리 친 음표까지 시간 맵이 따라가
타이밍 오차가 0으로 흡수된다. 국소 Theil–Sen 회귀(이웃 대응점들의 중앙값 기울기)를 쓰면
전체 템포·완만한 템포 변화는 따라가되 개별 음표의 튀는 타이밍은 따라가지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.events import NoteEvent, group_onsets, sort_events


# ---------------------------------------------------------------------------
# 시간 맵
# ---------------------------------------------------------------------------

def _interp_extrap(t, x: np.ndarray, y: np.ndarray):
    """구간 선형 보간 + 양 끝 선형 외삽."""
    t = np.asarray(t, dtype=float)
    if len(x) == 1:
        return y[0] + (t - x[0])
    out = np.interp(t, x, y)
    lo, hi = t < x[0], t > x[-1]
    s0 = (y[1] - y[0]) / (x[1] - x[0])
    s1 = (y[-1] - y[-2]) / (x[-1] - x[-2])
    out = np.where(lo, y[0] + (t - x[0]) * s0, out)
    out = np.where(hi, y[-1] + (t - x[-1]) * s1, out)
    return out


@dataclass
class TimeMap:
    """기준 시각(ref, s) -> 기대 연주 시각(perf, s). x, y 모두 단조 증가."""
    x: np.ndarray
    y: np.ndarray

    def __call__(self, t):
        return _interp_extrap(t, self.x, self.y)

    def inverse(self, t):
        return _interp_extrap(t, self.y, self.x)

    def slope(self, t, h: float = 0.25):
        """국소 템포 배율 (연주 초 / 기준 초). >1 이면 기준보다 느리게 연주 중."""
        t = np.asarray(t, dtype=float)
        return (self(t + h) - self(t - h)) / (2 * h)

    @classmethod
    def linear(cls, ref: Sequence[NoteEvent], perf: Sequence[NoteEvent]) -> "TimeMap":
        """처음·마지막 onset을 맞추는 선형 맵 (대응점이 부족할 때 / baseline 용)."""
        if not ref or not perf:
            return cls(np.array([0.0]), np.array([0.0]))
        r0, r1 = min(e.onset for e in ref), max(e.onset for e in ref)
        p0, p1 = min(e.onset for e in perf), max(e.onset for e in perf)
        if r1 - r0 < 1e-6 or p1 - p0 < 1e-6:
            return cls(np.array([r0]), np.array([p0]))
        return cls(np.array([r0, r1]), np.array([p0, p1]))


# ---------------------------------------------------------------------------
# Baseline: 순서 기반 매칭
# ---------------------------------------------------------------------------

def baseline_pairs(
    ref: Sequence[NoteEvent], perf: Sequence[NoteEvent]
) -> list[tuple[NoteEvent | None, NoteEvent | None]]:
    """onset 순서대로 1:1 대응. 남는 쪽은 누락/추가."""
    ref, perf = sort_events(ref), sort_events(perf)
    n = max(len(ref), len(perf))
    return [(ref[i] if i < len(ref) else None, perf[i] if i < len(perf) else None) for i in range(n)]


# ---------------------------------------------------------------------------
# DTW
# ---------------------------------------------------------------------------

def group_cost_matrix(ref_groups, perf_groups) -> np.ndarray:
    """onset 그룹 간 비용 = 1 - Jaccard(음높이 집합). 템포와 무관."""
    A = [{e.pitch for e in g} for g in ref_groups]
    B = [{e.pitch for e in g} for g in perf_groups]
    C = np.empty((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            C[i, j] = 1.0 - len(a & b) / len(a | b)
    return C


def dtw(C: np.ndarray) -> tuple[list[tuple[int, int]], float]:
    """표준 DTW (step: 대각, 세로, 가로). 반환: 경로 [(i, j), ...], 누적 비용."""
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Ci = C[i - 1]
        for j in range(1, m + 1):
            D[i, j] = Ci[j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        # 동점이면 대각선 우선
        _, i, j = min(
            (D[i - 1, j - 1], i - 1, j - 1),
            (D[i - 1, j], i - 1, j),
            (D[i, j - 1], i, j - 1),
            key=lambda s: s[0],
        )
    path.reverse()
    return path, float(D[n, m])


def anchors_from_path(path, C, ref_groups, perf_groups, max_cost: float = 0.5):
    """DTW 경로에서 신뢰할 수 있는 대응점 (ref onset, perf onset) 추출.

    - 각 기준 그룹마다 경로상 비용이 가장 낮은 연주 그룹 1개
    - 비용 > max_cost 인 대응은 버림 (음이 거의 안 맞음)
    - 같은 연주 그룹에 여러 기준 그룹이 붙으면 비용이 유일하게 최소인 것만 남기고, 동점이면 모두 버림
      (예: 반복음 C C 중 하나를 빠뜨린 경우 어느 쪽인지 모호)
    - 연주 시각이 단조 증가하도록 정리
    """
    best: dict[int, tuple[float, int]] = {}
    for i, j in path:
        c = C[i, j]
        if c <= max_cost and (i not in best or c < best[i][0]):
            best[i] = (c, j)

    by_j: dict[int, list[tuple[float, int]]] = {}
    for i, (c, j) in best.items():
        by_j.setdefault(j, []).append((c, i))
    pairs = []
    for j, cands in by_j.items():
        cands.sort()
        if len(cands) == 1 or cands[0][0] < cands[1][0]:
            pairs.append((cands[0][1], j))
    pairs.sort()

    xs, ys = [], []
    for i, j in pairs:
        x, y = ref_groups[i][0].onset, perf_groups[j][0].onset
        if not ys or (y > ys[-1] and x > xs[-1]):
            xs.append(x)
            ys.append(y)
    return np.array(xs), np.array(ys)


def smooth_anchors(x: np.ndarray, y: np.ndarray, half_window: int = 4) -> np.ndarray:
    """국소 Theil–Sen 회귀로 대응점 평활화 (각 점마다 앞뒤 half_window 개 이웃 사용)."""
    n = len(x)
    if n < 3:
        return y.copy()
    out = np.empty(n)
    for k in range(n):
        lo, hi = max(0, k - half_window), min(n, k + half_window + 1)
        xs, ys = x[lo:hi], y[lo:hi]
        i, j = np.triu_indices(len(xs), 1)
        slope = np.median((ys[j] - ys[i]) / (xs[j] - xs[i]))
        icpt = np.median(ys - slope * xs)
        out[k] = slope * x[k] + icpt
    # 단조 증가 보장
    for k in range(1, n):
        if out[k] <= out[k - 1]:
            out[k] = out[k - 1] + 1e-6
    return out


@dataclass
class DTWAlignment:
    time_map: TimeMap
    path: list[tuple[int, int]]
    cost: np.ndarray
    ref_groups: list[list[NoteEvent]]
    perf_groups: list[list[NoteEvent]]
    raw_anchors: tuple[np.ndarray, np.ndarray]


def dtw_align(
    ref: Sequence[NoteEvent],
    perf: Sequence[NoteEvent],
    ref_group_tol: float = 0.03,
    perf_group_tol: float = 0.05,
    anchor_max_cost: float = 0.5,
    half_window: int = 4,
) -> DTWAlignment:
    ref_groups = group_onsets(ref, tol=ref_group_tol)
    perf_groups = group_onsets(perf, tol=perf_group_tol)
    if not ref_groups or not perf_groups:
        return DTWAlignment(TimeMap.linear(ref, perf), [], np.zeros((0, 0)), ref_groups, perf_groups,
                            (np.array([]), np.array([])))
    C = group_cost_matrix(ref_groups, perf_groups)
    path, _ = dtw(C)
    x, y = anchors_from_path(path, C, ref_groups, perf_groups, max_cost=anchor_max_cost)
    if len(x) < 2:
        tmap = TimeMap.linear(ref, perf)
    else:
        tmap = TimeMap(x, smooth_anchors(x, y, half_window=half_window))
    return DTWAlignment(tmap, path, C, ref_groups, perf_groups, (x, y))
