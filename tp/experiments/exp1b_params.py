"""실험 1b: DTW 파이프라인 파라미터 민감도.

기본값을 중심으로 한 번에 파라미터 하나씩 바꿔 가며(one-at-a-time) 유형까지 맞춘 F1 을 측정한다.

스윕
- A. max_dt (짝지을 수 있는 최대 시간 차): 고정값 vs 템포 비례
- B. timing_tol (타이밍 허용 오차): 고정값 vs 템포 비례, 연주 흔들림 보통/큼 두 조건
- C. pitch_penalty (음높이 다른 음을 짝지을 때 추가 비용)
- D. unmatched_cost (짝 없는 음표 1개 비용)
- E. half_window (시간 맵 평활화 이웃 수)

데이터: 곡 3개 × 템포 조건 2개(global, drift) × 오류 비율(10%, 20%) × N
실행: uv run python experiments/exp1b_params.py [--n 20]
출력: experiments/results/exp1b/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fixtures  # noqa: E402
from src.align import dtw_align  # noqa: E402
from src.compare import compare  # noqa: E402
from src.evaluate import aggregate, case_counts  # noqa: E402
from src.synth import SynthConfig, make_case, prepare_reference  # noqa: E402

OUT = ROOT / "experiments" / "results" / "exp1b"

# 스윕 중심값 = 실험 1 당시 기본값 (이 실험 결과로 새 기본값을 정했으므로 재현을 위해 고정)
DEFAULTS = dict(max_dt=0.3, timing_tol=0.1, pitch_penalty=0.3, unmatched_cost=0.5, half_window=4,
                relative_max_dt=False, relative_tol=False, interval_penalty=0.0)
# 이 실험으로 바꾼 값 (src/compare.py 기본값)
CHOSEN = dict(max_dt=0.4, timing_tol=0.12)

TEMPO = {
    "global": dict(tempo_scale=(0.8, 1.25), offset=(0.0, 2.0), drift=(0.0, 0.0)),
    "drift": dict(tempo_scale=(0.85, 1.2), offset=(0.0, 2.0), drift=(-0.25, 0.25)),
}
JITTER = {
    "보통": dict(jitter_std=0.012, jitter_clip=0.025),
    "큼": dict(jitter_std=0.03, jitter_clip=0.07),
}
RATES = [0.1, 0.2]

# (스윕 이름, 파라미터 이름, 값 목록, 변형 목록[(라벨, 추가 설정)], 사용할 지터 조건들)
SWEEPS = [
    ("A", "max_dt", [0.15, 0.2, 0.3, 0.4, 0.5, 0.6],
     [("고정", {}), ("템포 비례", {"relative_max_dt": True})], ["보통"]),
    ("B", "timing_tol", [0.04, 0.06, 0.08, 0.1, 0.12, 0.14],
     [("고정", {}), ("템포 비례", {"relative_tol": True})], ["보통", "큼"]),
    ("C", "pitch_penalty", [0.1, 0.3, 0.5, 0.7, 0.9], [("", {})], ["보통"]),
    ("D", "unmatched_cost", [0.2, 0.3, 0.4, 0.5, 0.7, 1.0], [("", {})], ["보통"]),
    ("E", "half_window", [1, 2, 3, 4, 6, 8], [("", {})], ["보통"]),
]

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def make_cases(n: int, seed: int):
    rng = np.random.default_rng(seed)
    cases = []
    for song, ev in fixtures.songs().items():
        ref = prepare_reference(ev, fixtures.TEMPO)
        for tcond, tp in TEMPO.items():
            for jcond, jp in JITTER.items():
                for rate in RATES:
                    cfg = SynthConfig(error_rate=rate, **tp, **jp)
                    for k in range(n):
                        cases.append(dict(song=song, tempo=tcond, jitter=jcond, rate=rate,
                                          case=make_case(ref, cfg, rng)))
    return cases


def run(cases) -> pd.DataFrame:
    rows = []
    tmap_cache: dict[tuple[int, int], object] = {}
    for sweep, pname, values, variants, jitters in SWEEPS:
        for vlabel, vextra in variants:
            for val in values:
                params = {**DEFAULTS, **vextra, pname: val}
                for ci, c in enumerate(cases):
                    if c["jitter"] not in jitters:
                        continue
                    case = c["case"]
                    hw = params["half_window"]
                    if (ci, hw) not in tmap_cache:
                        tmap_cache[(ci, hw)] = dtw_align(case.ref, case.perf, half_window=hw).time_map
                    res = compare(case.ref, case.perf, method="dtw", time_map=tmap_cache[(ci, hw)],
                                  **{k: v for k, v in params.items() if k != "half_window"})
                    for r in case_counts(res.results, case.labels):
                        if r["level"] == "type":
                            rows.append({"sweep": sweep, "param": pname, "variant": vlabel, "value": val,
                                         "tempo": c["tempo"], "jitter": c["jitter"], "rate": c["rate"], **r})
    return pd.DataFrame(rows)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


TITLES = {
    "max_dt": "A. 최대 짝 시간 차 max_dt [s]",
    "timing_tol": "B. 타이밍 허용 오차 τ [s]",
    "pitch_penalty": "C. 음정 불일치 비용 pitch_penalty",
    "unmatched_cost": "D. 짝 없음 비용 unmatched_cost",
    "half_window": "E. 시간 맵 평활화 이웃 수 half_window",
}


def plot(summary: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.2), facecolor=SURFACE)
    for ax, (sweep, pname, values, variants, jitters) in zip(axes, SWEEPS):
        _style(ax)
        d = summary[(summary.param == pname) & (summary.kind == "all")]
        series = [(vi, v, ji, j) for vi, (v, _) in enumerate(variants) for ji, j in enumerate(jitters)]
        for vi, v, ji, j in series:
            s = d[(d.variant == v) & (d.jitter == j)].sort_values("value")
            label = " · ".join(x for x in (v, f"흔들림 {j}" if len(jitters) > 1 else "") if x) or "DTW"
            # 색 = 흔들림 조건(또는 변형), 선 모양 = 고정(실선) / 템포 비례(파선) -> 겹쳐도 구분
            ci = ji if len(jitters) > 1 else vi
            ax.plot(s.value, s.f1, color=COLORS[ci], marker=MARKERS[vi], markersize=5, linewidth=2,
                    linestyle="-" if vi == 0 else (0, (3, 2)), markeredgecolor=SURFACE,
                    markeredgewidth=1.2, label=label, alpha=1.0 if vi == 0 else 0.85)
        ax.axvline(DEFAULTS[pname], color=INK2, linewidth=0.8, linestyle=":")
        if pname in CHOSEN:
            ax.axvline(CHOSEN[pname], color=INK, linewidth=1.0, linestyle="--")
        ax.set_title(TITLES[pname], fontsize=9, color=INK, loc="left")
        ax.set_ylim(0.5, 1.0)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                      ncol=2, handlelength=2.5)
    axes[0].set_ylabel("유형까지 맞춘 F1", fontsize=9, color=INK2)
    fig.suptitle("파라미터 민감도 (점선 = 기존 기본값, 파선 = 새 기본값)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    korean = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR") if f in installed]
    plt.rcParams["font.family"] = korean[:1] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cases = make_cases(args.n, args.seed)
    df = run(cases)
    df.to_csv(OUT / "counts.csv", index=False)
    summary = aggregate(df, ["sweep", "param", "variant", "jitter", "value", "kind"])
    summary.to_csv(OUT / "summary.csv", index=False)
    plot(summary, OUT / "sensitivity.png")

    md = ["# 실험 1b: 파라미터 민감도", "",
          f"- 케이스: 곡 3 × 템포 {list(TEMPO)} × 흔들림 {list(JITTER)} × 오류 비율 {RATES} × {args.n} = {len(cases)}, seed={args.seed}",
          f"- 기존 기본값: {DEFAULTS}",
          "- 지표: 유형까지 맞춘 micro F1 (괄호 없는 표는 전체, 유형별은 summary.csv)", ""]
    for sweep, pname, values, variants, jitters in SWEEPS:
        d = summary[(summary.param == pname) & (summary.kind.isin(["all", "pitch", "missing", "extra", "early", "late"]))]
        p = d.pivot_table(index=["variant", "jitter", "value"], columns="kind", values="f1").reset_index()
        p = p[["variant", "jitter", "value", "all", "pitch", "missing", "extra", "early", "late"]]
        md += [f"## {TITLES[pname]}", "", to_md(p), ""]
    md += [
        "## 해석 및 결정",
        "",
        "- **A. max_dt**: 0.3 → 0.4 에서 최고. 0.3 이하는 큰 타이밍 오류(× 느린 템포)가 짝 범위를 벗어나 누락+추가로 쪼개짐."
        " 템포 비례 적용 시 소폭 추가 개선 → **0.4, 템포 비례 채택**.",
        "- **B. τ**: 흔들림 보통일 때는 0.08~0.14 평탄. 흔들림 큼에서는 τ ≤ 0.1 이 정상 음을 타이밍 오류로 오검출"
        " → **0.12 채택**. 템포 비례 τ 는 차이 미미해 고정값 유지.",
        "  - 주의: 최적 τ 는 합성 데이터의 지터/오류 크기 분포에 의존. 실제 연주에서는 음악적 기준(박 길이 대비 비율 등)으로 재검토.",
        "- **C, D. pitch_penalty / unmatched_cost**: 극단값(pp 0.9, uc 0.2)에서만 상승. 이는 \"거의 동시에 친 경우만 음정 오류\"로 보게 만드는 설정으로,"
        " 합성기가 음정 오류를 항상 제 박에 넣기 때문에 생기는 이득 (누락+추가를 음정 오류로 합치는 경우가 줄어듦)."
        " 라벨 정의에 따른 효과라 **기존값 유지**.",
        "- **E. half_window**: 4 에서 최고. 1 은 타이밍 오류를 시간 맵이 따라가 흡수, 6 이상은 점진적 템포 변화를 못 따라감 → **4 유지**.",
        "",
        "![sensitivity](sensitivity.png)",
    ]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\ndone in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
