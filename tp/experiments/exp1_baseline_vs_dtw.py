"""실험 1: 순서 기반 baseline vs DTW 정렬 (MIDI–MIDI, 합성 오류 데이터).

조건
- 곡: twinkle_melody, twinkle_twohand, ode_melody
- 오류 비율: 5%, 10%, 20%, 30%
- 템포 조건: none(템포 동일) / global(전체 0.8~1.25배 + 시작 지연) / drift(global + 점진적 템포 변화)
- 조건당 케이스 N개 (기본 30)

실행: uv run python experiments/exp1_baseline_vs_dtw.py [--n 30] [--seed 0]
출력: experiments/results/exp1/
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
from src.compare import compare  # noqa: E402
from src.errors import ERROR_KINDS  # noqa: E402
from src.evaluate import aggregate, case_counts, confusion_rows  # noqa: E402
from src.synth import SynthConfig, make_case, prepare_reference  # noqa: E402

OUT = ROOT / "experiments" / "results" / "exp1"

RATES = [0.05, 0.1, 0.2, 0.3]
TEMPO_CONDITIONS = {
    "none": dict(tempo_scale=(1.0, 1.0), offset=(0.0, 0.0), drift=(0.0, 0.0)),
    "global": dict(tempo_scale=(0.8, 1.25), offset=(0.0, 2.0), drift=(0.0, 0.0)),
    "drift": dict(tempo_scale=(0.85, 1.2), offset=(0.0, 2.0), drift=(-0.25, 0.25)),
}
METHODS = ["baseline", "dtw"]

# 차트 색 (dataviz 기본 팔레트 categorical slot 1, 2)
COLORS = {"dtw": "#2a78d6", "baseline": "#eb6834"}
MARKERS = {"dtw": "o", "baseline": "s"}
LABELS = {"dtw": "DTW", "baseline": "Baseline (순서)"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def run(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows, conf = [], []
    songs = fixtures.songs()
    for song, events in songs.items():
        ref = prepare_reference(events, fixtures.TEMPO)
        for tcond, tparams in TEMPO_CONDITIONS.items():
            for rate in RATES:
                cfg = SynthConfig(error_rate=rate, **tparams)
                for k in range(n):
                    case = make_case(ref, cfg, rng)
                    for method in METHODS:
                        t0 = time.perf_counter()
                        res = compare(case.ref, case.perf, method=method)
                        dt = time.perf_counter() - t0
                        for r in case_counts(res.results, case.labels):
                            rows.append({"song": song, "tempo": tcond, "rate": rate, "case": k,
                                         "method": method, "sec": dt, **r})
                        for r in confusion_rows(res.results, case.labels):
                            conf.append({"tempo": tcond, "method": method, **r})
    return pd.DataFrame(rows), pd.DataFrame(conf)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_f1_by_rate(summary: pd.DataFrame, level: str, path: Path, title: str):
    d = summary[(summary.level == level) & (summary.kind == "all")]
    conds = list(TEMPO_CONDITIONS)
    fig, axes = plt.subplots(1, len(conds), figsize=(10, 3.4), sharey=True, facecolor=SURFACE)
    for ax, cond in zip(axes, conds):
        _style(ax)
        for m in METHODS:
            s = d[(d.tempo == cond) & (d.method == m)].sort_values("rate")
            ax.plot(s.rate * 100, s.f1, color=COLORS[m], marker=MARKERS[m], markersize=6,
                    linewidth=2, markeredgecolor=SURFACE, markeredgewidth=1.5, label=LABELS[m])
            ax.annotate(f"{s.f1.iloc[-1]:.2f}", (s.rate.iloc[-1] * 100, s.f1.iloc[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.set_title({"none": "템포 동일", "global": "전체 템포 변화", "drift": "점진적 템포 변화"}[cond],
                     fontsize=10, color=INK)
        ax.set_xticks([r * 100 for r in RATES])
        ax.set_xlabel("오류 비율 (%)", fontsize=9, color=INK2)
        ax.set_xlim(2, 34)
    axes[0].set_ylabel("F1", fontsize=9, color=INK2)
    axes[0].set_ylim(0, 1.05)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_kind_bars(summary_kind: pd.DataFrame, path: Path, title: str):
    d = summary_kind[summary_kind.kind.isin(ERROR_KINDS)]
    kinds = ERROR_KINDS
    x = np.arange(len(kinds))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 3.4), facecolor=SURFACE)
    _style(ax)
    for i, m in enumerate(METHODS):
        vals = [d[(d.method == m) & (d.kind == k)].f1.iloc[0] for k in kinds]
        bars = ax.bar(x + (i - 0.5) * w, vals, width=w, color=COLORS[m], label=LABELS[m],
                      edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels({"pitch": "음정", "missing": "누락", "extra": "추가",
                        "early": "빠름", "late": "늦음"}[k] for k in kinds)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    korean = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR") if f in installed]
    plt.rcParams["font.family"] = korean[:1] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df, conf = run(args.n, args.seed)
    df.to_csv(OUT / "counts.csv", index=False)
    order = ["correct", "pitch", "missing", "extra", "early", "late"]
    cm = (pd.crosstab(conf[conf.method == "dtw"].truth, conf[conf.method == "dtw"].pred)
          .reindex(index=order, columns=order, fill_value=0))
    cm.to_csv(OUT / "confusion_dtw.csv")

    summary = aggregate(df, ["level", "kind", "tempo", "rate", "method"])
    summary.to_csv(OUT / "summary.csv", index=False)
    by_kind = aggregate(df[df.level == "type"], ["kind", "method"])
    by_kind_tempo = aggregate(df[df.level == "type"], ["tempo", "kind", "method"])
    by_song = aggregate(df[(df.level == "note")], ["song", "tempo", "method"])

    plot_f1_by_rate(summary, "note", OUT / "f1_note.png", "음표 단위 오류 검출 F1 (유형 무관)")
    plot_f1_by_rate(summary, "type", OUT / "f1_type.png", "오류 유형까지 맞춘 F1")
    plot_f1_by_rate(summary, "measure", OUT / "f1_measure.png", "마디 단위 위치 F1")
    plot_kind_bars(by_kind, OUT / "f1_by_kind.png", "오류 유형별 F1 (전체 조건 합산)")

    def pivot(level):
        s = summary[(summary.level == level) & (summary.kind == "all")]
        p = s.pivot_table(index=["tempo", "rate"], columns="method", values="f1").reset_index()
        p["tempo"] = pd.Categorical(p["tempo"], list(TEMPO_CONDITIONS))
        return p.sort_values(["tempo", "rate"])[["tempo", "rate", *METHODS]]

    sec = df.drop_duplicates(["song", "tempo", "rate", "case", "method"]).groupby("method")["sec"].mean()
    n_cases = df.drop_duplicates(["song", "tempo", "rate", "case"]).shape[0]
    md = [
        "# 실험 1 결과: Baseline(순서 매칭) vs DTW",
        "",
        f"- 케이스 수: {n_cases} (곡 {df.song.nunique()} × 템포 조건 {len(TEMPO_CONDITIONS)} × 오류 비율 {len(RATES)} × {args.n}), seed={args.seed}",
        f"- 평균 처리 시간/케이스: " + ", ".join(f"{m} {sec[m] * 1000:.1f} ms" for m in METHODS),
        "- 지표: TP/FP/FN 을 조건 내 모든 케이스에서 합산한 micro P/R/F1",
        "",
        "## 음표 단위 F1 (유형 무관)",
        to_md(pivot("note")),
        "",
        "## 유형까지 맞춘 F1",
        to_md(pivot("type")),
        "",
        "## 마디 단위 F1",
        to_md(pivot("measure")),
        "",
        "## 오류 유형별 (전체 조건 합산)",
        to_md(by_kind[["kind", "method", "tp", "fp", "fn", "precision", "recall", "f1"]]),
        "",
        "## 오류 유형별 × 템포 조건 (DTW)",
        to_md(by_kind_tempo[by_kind_tempo.method == "dtw"][["tempo", "kind", "tp", "fp", "fn", "precision", "recall", "f1"]]),
        "",
        "## DTW 혼동 행렬 (행 = 정답, 열 = 예측, 전체 조건 합산)",
        "",
        "기준 음표는 각 1회, 정답 추가음은 해당 연주 음표 기준으로 1회 집계.",
        "",
        to_md(cm.reset_index().rename(columns={"truth": "정답 \\ 예측"})),
        "",
        "## 곡별 음표 단위 F1",
        to_md(by_song.pivot_table(index=["song", "tempo"], columns="method", values="f1").reset_index()),
        "",
        "![note](f1_note.png)",
        "![type](f1_type.png)",
        "![measure](f1_measure.png)",
        "![kind](f1_by_kind.png)",
    ]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:24]))
    print(f"\ndone in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
