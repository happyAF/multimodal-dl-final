"""실험 2b: 오디오 열화 조건별 전사 정확도와 오류 검출 성능.

조건
- A        : 연주 MIDI 직접 비교 (전사 없음, 상한선)
- clean    : 깨끗한 합성 오디오 전사 (실험 2 의 B)
- reverb, noise20, noise10, other_piano, pedal, phone, hard : 열화 오디오 전사 (notebooks/colab_degrade.ipynb)

입력: data/colab/{in,labels,manifest.csv}, data/colab/out/transcribed, data/colab/out/degraded/<조건>
실행: uv run python experiments/exp2b_degraded.py
출력: experiments/results/exp2b/
"""

from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "experiments"))

from exp2_transcription import (  # noqa: E402
    COLAB, describe_missed, describe_spurious, load_case, match_transcription, relabel_b, to_md,
)
from src.colab_io import references  # noqa: E402
from src.compare import compare  # noqa: E402
from src.evaluate import aggregate, case_counts, confusion_rows  # noqa: E402
from src.events import load_midi  # noqa: E402

OUT = ROOT / "experiments" / "results" / "exp2b"
CONDS = ["clean", "reverb", "noise20", "noise10", "other_piano", "pedal", "phone", "hard"]
COND_KO = {"A": "A: MIDI 직접", "clean": "깨끗한 오디오", "reverb": "잔향", "noise20": "잡음 20dB",
           "noise10": "잡음 10dB", "other_piano": "다른 피아노 음색", "pedal": "서스테인 페달",
           "phone": "스마트폰 흉내", "hard": "모두 적용(hard)"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def trans_path(cond: str, cid: str) -> Path:
    base = COLAB / "out"
    return base / "transcribed" / f"{cid}.mid" if cond == "clean" else base / "degraded" / cond / f"{cid}.mid"


def _style(ax, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(trans: pd.DataFrame, det: pd.DataFrame, fa: pd.DataFrame, a_f1: float, path: Path):
    order = CONDS
    y = np.arange(len(order))[::-1]
    labels = [COND_KO[c] for c in order]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.2, 1, 0.8]})

    # 1) 전사 정밀도 / 재현율
    ax = axes[0]
    _style(ax)
    t = trans.set_index("cond").loc[order]
    h = 0.38
    ax.barh(y + h / 2, t.precision, h, color=BLUE, label="정밀도 (잘못 만든 음이 적을수록 ↑)", edgecolor=SURFACE, linewidth=1.5)
    ax.barh(y - h / 2, t.recall, h, color=ORANGE, label="재현율 (놓친 음이 적을수록 ↑)", edgecolor=SURFACE, linewidth=1.5)
    for yy, p, r in zip(y, t.precision, t.recall):
        ax.text(p - 0.002, yy + h / 2, f"{p:.3f}", va="center", ha="right", fontsize=7, color="white")
        ax.text(r - 0.002, yy - h / 2, f"{r:.3f}", va="center", ha="right", fontsize=7, color="white")
    lo = max(0.0, min(t.precision.min(), t.recall.min()) - 0.08)
    ax.set_xlim(lo, 1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("① 전사 정확도 (음높이 + onset 50ms)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, -0.28), ncol=1)

    # 2) 오류 검출 F1 (유형까지)
    ax = axes[1]
    _style(ax)
    d = det.set_index("cond").loc[order]
    ax.barh(y, d.f1, 0.6, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
    for yy, v in zip(y, d.f1):
        ax.text(v - 0.004, yy, f"{v:.3f}", va="center", ha="right", fontsize=7.5, color="white")
    ax.axvline(a_f1, color=INK, linestyle="--", linewidth=1)
    ax.text(a_f1 + 0.004, y[-1] - 0.75, f"A: MIDI 직접 {a_f1:.3f}", fontsize=7.5, color=INK, va="center")
    lo = max(0.0, d.f1.min() - 0.1)
    ax.set_xlim(lo, 1.0)
    ax.set_ylim(y[-1] - 1.2, y[0] + 0.6)
    ax.set_title("② 오류 검출 F1 (유형까지, 오류 10·20%)", fontsize=10, color=INK, loc="left")

    # 3) 오류 없는 연주에서 오검출 / 분
    ax = axes[2]
    _style(ax)
    f = fa.set_index("cond").loc[order]
    ax.barh(y, f.per_minute, 0.6, color=ORANGE, edgecolor=SURFACE, linewidth=1.5)
    for yy, v in zip(y, f.per_minute):
        ax.text(v + 0.05, yy, f"{v:.1f}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, max(1.0, f.per_minute.max() * 1.25))
    ax.set_title("③ 틀리지 않은 연주의 오검출 (개/분)", fontsize=10, color=INK, loc="left")

    fig.suptitle("실험 2b: 녹음 조건이 나빠질 때 전사와 오류 검출이 얼마나 떨어지는가", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    korean = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR") if f in installed]
    plt.rcParams["font.family"] = korean[:1] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    refs = references()
    manifest = pd.read_csv(COLAB / "manifest.csv")
    counts, tr_rows, spur_rows, missed_rows, case_rows, conf = [], [], [], [], [], []

    for _, m in manifest.iterrows():
        cid, ref_name, rate = m.case_id, m.ref, m.rate
        ref = refs[ref_name]
        perf_a, _, labels = load_case(cid)

        variants = [("A", perf_a, None)]
        for cond in CONDS:
            raw = load_midi(trans_path(cond, cid), annotate=False)
            pairs, missed, spurious, lag = match_transcription(perf_a, raw)
            tr_rows.append({"cond": cond, "case_id": cid, "ref": ref_name, "rate": rate,
                            "tp": len(pairs), "fn": len(missed), "fp": len(spurious), "lag_ms": lag * 1000,
                            "onset_mae_ms": float(np.mean([abs(y.onset - lag - x.onset) for x, y in pairs])) * 1000
                            if pairs else np.nan})
            spur_rows += [{"cond": cond, "ref": ref_name, **describe_spurious(y, perf_a)} for y in spurious]
            missed_rows += [{"cond": cond, "ref": ref_name, **describe_missed(x, perf_a)} for x in missed]
            variants.append((cond, relabel_b(raw, pairs, spurious), None))

        for cond, perf, _ in variants:
            res = compare(ref, perf)
            for r in case_counts(res.results, labels):
                counts.append({"cond": cond, "case_id": cid, "ref": ref_name, "rate": rate, **r})
            if rate > 0:
                for r in confusion_rows(res.results, labels):
                    conf.append({"cond": cond, **r})
            case_rows.append({"cond": cond, "case_id": cid, "ref": ref_name, "rate": rate,
                              "reported": sum(x.kind != "correct" for x in res.results),
                              "minutes": max(e.offset for e in perf) / 60})

    counts, tr, spur, missed = map(pd.DataFrame, (counts, tr_rows, spur_rows, missed_rows))
    cases, conf = pd.DataFrame(case_rows), pd.DataFrame(conf)
    for name, df in [("counts", counts), ("transcription", tr), ("spurious_notes", spur),
                     ("missed_notes", missed), ("cases", cases)]:
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")

    # 1) 전사 정확도 (조건별, 곡 합산)
    tg = tr.groupby("cond")[["tp", "fn", "fp"]].sum()
    tg["precision"] = tg.tp / (tg.tp + tg.fp)
    tg["recall"] = tg.tp / (tg.tp + tg.fn)
    tg["f1"] = 2 * tg.precision * tg.recall / (tg.precision + tg.recall)
    tg["onset_mae_ms"] = tr.groupby("cond").onset_mae_ms.mean()
    tg = tg.reindex(CONDS).round(4).reset_index()

    # 2) 오류 검출 (오류 10·20% 케이스)
    err = counts[counts.rate > 0]
    det_all = aggregate(err, ["level", "kind", "cond"])
    det_type = det_all[(det_all.level == "type") & (det_all.kind == "all")][["cond", "precision", "recall", "f1"]]
    det_note = det_all[(det_all.level == "note") & (det_all.kind == "all")][["cond", "f1"]].rename(columns={"f1": "note_f1"})
    det_meas = det_all[(det_all.level == "measure") & (det_all.kind == "all")][["cond", "f1"]].rename(columns={"f1": "measure_f1"})
    det = det_type.merge(det_note, on="cond").merge(det_meas, on="cond")
    det = det.set_index("cond").reindex(["A", *CONDS]).reset_index()
    by_kind = det_all[(det_all.level == "type") & (det_all.kind != "all")].pivot_table(
        index="cond", columns="kind", values="f1").reindex(["A", *CONDS])[["pitch", "missing", "extra", "early", "late"]].round(3).reset_index()
    by_song = aggregate(err[err.level == "type"], ["ref", "cond"]).pivot_table(
        index="cond", columns="ref", values="f1").reindex(["A", *CONDS]).round(3).reset_index()

    # 3) 오류 없는 연주에서 오검출
    clean_cases = cases[cases.rate == 0]
    fa = clean_cases.groupby("cond").agg(cases=("case_id", "count"), reported=("reported", "sum"),
                                         minutes=("minutes", "sum")).reset_index()
    fa["per_minute"] = (fa.reported / fa.minutes).round(2)
    fa = fa.set_index("cond").reindex(["A", *CONDS]).reset_index()

    # 4) 잘못 생긴 음 / 놓친 음 유형
    spur_kind = (spur.groupby(["cond", "kind"]).size().unstack(fill_value=0).reindex(CONDS).fillna(0).astype(int)
                 if not spur.empty else pd.DataFrame())
    miss_kind = (missed.assign(where=np.where(missed.in_chord, "화음 안", "단음"))
                 .groupby(["cond", "where"]).size().unstack(fill_value=0).reindex(CONDS).fillna(0).astype(int)
                 if not missed.empty else pd.DataFrame())

    order = ["correct", "pitch", "missing", "extra", "early", "late"]
    hard_cm = pd.crosstab(conf[conf.cond == "hard"].truth, conf[conf.cond == "hard"].pred).reindex(
        index=order, columns=order, fill_value=0)

    a_f1 = float(det.set_index("cond").loc["A", "f1"])
    plot(tg, det[det.cond != "A"], fa[fa.cond != "A"], a_f1, OUT / "degraded.png")

    def ko(df):
        df = df.copy()
        df.insert(1, "조건", df["cond"].map(COND_KO))
        return df

    timing = pd.concat([pd.read_csv(COLAB / "out" / "degraded" / c / "timing.csv") for c in CONDS[1:]])
    md = [
        "# 실험 2b 결과: 오디오 열화 조건별 전사 정확도와 오류 검출 성능",
        "",
        f"- 케이스 {len(manifest)}개 × 조건 {len(CONDS)}개 (+ A: MIDI 직접 비교), 열화 오디오 생성·전사: `notebooks/colab_degrade.ipynb`",
        f"- 전사 속도 (모델 1회 로딩): 평균 {timing.transcribe_sec.mean():.2f}s/곡 (Colab T4)",
        "- 조건: reverb=잔향 RT60 1.2s / noise20·10=핑크 노이즈 SNR 20·10dB / other_piano=TimGM6mb 음색 /"
        " pedal=레가토 페달 / phone=대역제한+16kHz+압축+작은 방+SNR30 / hard=다른 음색+페달+잔향+SNR15",
        "",
        "## 1. 전사 정확도 (연주 MIDI 대비, 같은 음높이 + onset 50ms)",
        to_md(ko(tg)),
        "",
        "## 2. 오류 검출 성능 (오류 10%·20% 케이스)",
        to_md(ko(det.round(4))),
        "",
        "### 오류 유형별 F1",
        to_md(ko(by_kind)),
        "",
        "### 곡별 F1 (유형까지)",
        to_md(ko(by_song)),
        "",
        "## 3. 틀리지 않은 연주에서의 오검출",
        to_md(ko(fa)),
        "",
        "## 4. 전사 오류 유형",
        "",
        "### 잘못 생긴 음 (전사가 만들어낸 없는 음)",
        to_md(ko(spur_kind.reset_index())) if not spur_kind.empty else "(없음)",
        "",
        "### 놓친 음",
        to_md(ko(miss_kind.reset_index())) if not miss_kind.empty else "(없음)",
        "",
        "## 5. hard 조건 혼동 행렬 (행 = 정답, 열 = 예측)",
        to_md(hard_cm.reset_index().rename(columns={"truth": "정답 \\ 예측"})),
        "",
        "![degraded](degraded.png)",
    ]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))
    print(f"\ndone in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
