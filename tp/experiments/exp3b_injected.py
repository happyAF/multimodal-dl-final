"""실험 3b: 실제 연주(take01 전사)에 합성 오류를 넣어 검출 성능 측정.

조건
- real       : take01 전사 MIDI (실제 사람의 템포 흔들림 + 미세 타이밍 + 전사 결과) 에 오류 주입
- mechanical : 같은 템포 흐름(take01 정렬의 time_map)으로 악보를 기계적으로 친 연주에 오류 주입
               (미세 타이밍 흔들림·전사 오차 없음) -> real 과 차이 = 실제 연주의 미세 흔들림 영향
오류 비율 5% / 10% / 20% x 각 20개 케이스, 오류 유형은 실험 1 과 같음 (pitch / missing / extra / timing 균등)
정답 = 주입한 오류 + (real 만) 원래 연주의 확인된 차이 4곳

실행: uv run python experiments/exp3b_injected.py
출력: experiments/results/exp3b/
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compare import compare  # noqa: E402
from src.evaluate import aggregate, case_counts, confusion_rows  # noqa: E402
from src.events import load_midi  # noqa: E402
from src.score import load_score, unroll  # noqa: E402
from src.synth import Label, SynthConfig, inject_errors  # noqa: E402

SCORE = ROOT / "data/scores/clementi-sonatina-op36no1-1st.mxl"
REC = ROOT / "data/recordings"
OUT = ROOT / "experiments/results/exp3b"
TAKE = "take01"
RATES = [0.05, 0.1, 0.2]
N = 20
OPTS = {"min_velocity": 10, "free_final_timing": True}
COND_KO = {"real": "실제 연주 (take01)", "mechanical": "기계적 연주 (같은 템포 흐름)"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def plot(type_f1: pd.DataFrame, kind_f1: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.4]})
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    w = 0.38
    for ax, df, xcol, labels, title in [
        (axes[0], type_f1, "rate", [f"{int(r * 100)}%" for r in RATES], "오류 비율별 F1 (유형까지)"),
        (axes[1], kind_f1, "kind", ["음정", "빠뜨림", "추가음", "빠름", "늦음"], "오류 유형별 F1 (전체 비율 합산)"),
    ]:
        x = np.arange(len(labels))
        for k, (cond, color) in enumerate([("mechanical", BLUE), ("real", ORANGE)]):
            v = df[df.cond == cond].set_index(xcol).f1.reindex(
                RATES if xcol == "rate" else ["pitch", "missing", "extra", "early", "late"]).values
            bars = ax.bar(x + (k - 0.5) * w, v, w, color=color, edgecolor=SURFACE, linewidth=1.5, label=COND_KO[cond])
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.2f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.1)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("F1", color=INK2)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("실험 3b: 실제 연주에 오류를 넣었을 때의 검출 성능", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in installed][:1] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    meta = json.loads((REC / "takes.json").read_text(encoding="utf-8"))[TAKE]
    ref = unroll(load_score(SCORE).events, [tuple(s) for s in meta["sections"]])
    perf_real = load_midi(REC / "transcribed" / f"{TAKE}.mid", annotate=False)
    perf_real = [e for e in perf_real if e.velocity >= OPTS["min_velocity"]]
    base = compare(ref, perf_real, **OPTS)
    tmap = base.time_map
    last = max(e.onset for e in ref)
    known = [Label(t["kind"], t["ref_id"], None, None) for t in meta["truth"]]
    for x in base.results:   # 확인된 차이의 연주 음표 id / 마디 채우기
        for i, k in enumerate(known):
            if x.ref is not None and x.ref.id == k.ref_id:
                known[i] = Label(k.kind, k.ref_id, x.perf.id if x.perf else None, x.measure)

    # 기계적 연주: 악보 음표를 같은 time_map 으로 배치 (흔들림·전사 오차 없음)
    perf_mech = [replace(r, onset=float(tmap(r.onset)), duration=float(tmap(r.offset) - tmap(r.onset)),
                         velocity=70, id=f"m{k}", measure=None, beat=None) for k, r in enumerate(ref)]
    conds = {
        "real": (perf_real, known),
        "mechanical": (perf_mech, []),
    }
    counts, conf = [], []
    for cond, (perf, kn) in conds.items():
        b = compare(ref, perf, time_map=tmap if cond == "mechanical" else None, **OPTS)
        matched = {x.ref.id: x.perf for x in b.results
                   if x.kind == "correct" and abs(x.ref.onset - last) > 1e-6}
        for rate in RATES:
            for k in range(N):
                rng = np.random.default_rng(1000 * int(rate * 100) + k)
                new, labels = inject_errors(ref, perf, matched, b.time_map, SynthConfig(error_rate=rate), rng, kn)
                res = compare(ref, new, **OPTS)
                for r in case_counts(res.results, labels):
                    counts.append({"cond": cond, "rate": rate, "k": k, **r})
                for r in confusion_rows(res.results, labels):
                    conf.append({"cond": cond, **r})
            print(f"{cond:10s} rate {rate:.2f} done ({time.time() - t0:.0f}s)", flush=True)

    counts, conf = pd.DataFrame(counts), pd.DataFrame(conf)
    counts.to_csv(OUT / "counts.csv", index=False, encoding="utf-8-sig")
    agg = aggregate(counts[counts.kind == "all"], ["cond", "rate", "level"])
    piv = agg.pivot_table(index=["cond", "rate"], columns="level", values="f1").reset_index()
    piv = piv[["cond", "rate", "type", "note", "measure"]]
    type_f1 = agg[agg.level == "type"][["cond", "rate", "precision", "recall", "f1"]]
    kind = aggregate(counts[(counts.level == "type") & (counts.kind != "all")], ["cond", "kind"])
    kind_f1 = kind[["cond", "kind", "precision", "recall", "f1"]]
    order = ["correct", "pitch", "missing", "extra", "early", "late"]
    cm = pd.crosstab(conf[conf.cond == "real"].truth, conf[conf.cond == "real"].pred).reindex(
        index=order, columns=order, fill_value=0)
    plot(type_f1, kind_f1, OUT / "f1.png")

    md = [
        "# 실험 3b 결과: 실제 연주(take01)에 합성 오류 주입",
        "",
        f"- 기준: 곡 전체 도돌이표 펼침 ({len(ref)}음), 오류 비율 {', '.join(f'{int(r * 100)}%' for r in RATES)} × {N}케이스",
        "- real = take01 전사 MIDI (사람 연주 + 전사), mechanical = 같은 템포 흐름의 기계적 연주 (미세 흔들림 없음)",
        "- 설정: min_velocity=10, 마지막 음 타이밍 판정 안 함, 그 밖은 실험 1b 기본값",
        "",
        "## F1 (수준별)",
        to_md(piv.round(3)),
        "",
        "## 유형까지 맞춘 Precision / Recall",
        to_md(type_f1.round(3)),
        "",
        "## 오류 유형별 (전체 비율 합산)",
        to_md(kind_f1.round(3)),
        "",
        "## real 조건 혼동 행렬 (행 = 정답, 열 = 예측)",
        to_md(cm.reset_index().rename(columns={"truth": "정답 \\ 예측"})),
        "",
        "![f1](f1.png)",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
