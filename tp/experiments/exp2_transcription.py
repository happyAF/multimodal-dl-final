"""실험 2: 오디오 전사 단계가 오류 검출 성능에 미치는 영향.

같은 합성 연주(정답 라벨 있음)에 대해
- (A) 연주 MIDI 를 그대로 비교           : 기준 vs 연주 MIDI
- (B) 오디오로 렌더링 후 Transkun 전사    : 기준 vs 전사 MIDI
를 비교하고, 전사 자체의 정확도(A 연주 MIDI vs B 전사 MIDI)와 전사 오류 유형을 분석한다.

입력: data/colab/in/*.mid (A), data/colab/out/transcribed/*.mid (B), data/colab/labels/*.json
실행: uv run python experiments/exp2_transcription.py
출력: experiments/results/exp2/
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
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.colab_io import references  # noqa: E402
from src.compare import compare  # noqa: E402
from src.evaluate import aggregate, case_counts, confusion_rows  # noqa: E402
from src.events import NoteEvent, group_onsets, load_midi  # noqa: E402
from src.synth import Label  # noqa: E402

COLAB = ROOT / "data" / "colab"
OUT = ROOT / "experiments" / "results" / "exp2"
ONSET_TOL = 0.05  # 전사 정확도 판정: 같은 음높이 + onset 차이 50ms 이내 (MIREX 기준)

COLORS = {"A": "#2a78d6", "B": "#eb6834"}
LABELS = {"A": "A: 연주 MIDI", "B": "B: 오디오 → 전사"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SONG_NAMES = {"clementi_m1-8": "클레멘티 1~8마디", "clementi_m16-23": "클레멘티 16~23마디",
              "twinkle_twohand": "작은 별 (양손)", "ode_melody": "환희의 송가 (멜로디)"}


def load_case(cid: str):
    lab = json.loads((COLAB / "labels" / f"{cid}.json").read_text(encoding="utf-8"))
    perf_a = load_midi(COLAB / "in" / f"{cid}.mid", annotate=False)
    perf_a = [replace(e, id=pid) for e, pid in zip(perf_a, lab["perf_ids_in_midi_order"])]
    perf_b = load_midi(COLAB / "out" / "transcribed" / f"{cid}.mid", annotate=False)
    labels = [Label(**l) for l in lab["labels"]]
    return perf_a, perf_b, labels


def match_transcription(a: list[NoteEvent], b: list[NoteEvent], tol: float = ONSET_TOL):
    """전사 음표(b) <-> 원래 연주 음표(a) 1:1 매칭 (같은 음높이, 전역 지연 보정 후 |onset 차| <= tol).

    반환: (짝 [(a, b)], 놓친 a, 잘못 생긴 b, 전역 지연[s])
    """
    if not a or not b:
        return [], list(a), list(b), 0.0
    pa = np.array([e.pitch for e in a])
    pb = np.array([e.pitch for e in b])
    oa = np.array([e.onset for e in a])
    ob = np.array([e.onset for e in b])
    # 전역 지연: 같은 음높이 최근접 onset 차이의 중앙값
    diffs = []
    for j in range(len(b)):
        same = np.where(pa == pb[j])[0]
        if len(same):
            k = same[np.argmin(np.abs(oa[same] - ob[j]))]
            diffs.append(ob[j] - oa[k])
    lag = float(np.median(diffs)) if diffs else 0.0
    d = np.abs((ob[None, :] - lag) - oa[:, None])
    cost = np.where((pa[:, None] == pb[None, :]) & (d <= tol), d, 1e6)
    r, c = linear_sum_assignment(cost)
    pairs = [(a[i], b[j]) for i, j in zip(r, c) if cost[i, j] < 1e6]
    ma = {id(x) for x, _ in pairs}
    mb = {id(y) for _, y in pairs}
    return pairs, [x for x in a if id(x) not in ma], [y for y in b if id(y) not in mb], lag


def relabel_b(perf_b, pairs, spurious):
    """전사 음표에 id 부여: 원래 연주 음표와 짝지어지면 같은 id, 아니면 t0, t1 ..."""
    id_of = {id(y): x.id for x, y in pairs}
    out, k = [], 0
    for e in perf_b:
        if id(e) in id_of:
            out.append(replace(e, id=id_of[id(e)]))
        else:
            out.append(replace(e, id=f"t{k}"))
            k += 1
    return out


def describe_missed(x: NoteEvent, a: list[NoteEvent]) -> dict:
    group = [e for e in a if abs(e.onset - x.onset) <= 0.05]
    same_prev = [e for e in a if e.pitch == x.pitch and 0 < x.onset - e.onset <= 0.5]
    return {"pitch": x.pitch, "velocity": x.velocity, "duration": round(x.duration, 3),
            "in_chord": len(group) > 1, "repeated_within_0.5s": bool(same_prev),
            "register": "낮음(<C3)" if x.pitch < 48 else ("높음(>=C5)" if x.pitch >= 72 else "중간")}


def describe_spurious(y: NoteEvent, a: list[NoteEvent]) -> dict:
    near = [e for e in a if abs(e.onset - y.onset) <= 0.1]
    if near:
        iv = min((y.pitch - e.pitch for e in near), key=abs)
    else:
        iv = None
    kind = ("근처 음 없음" if iv is None else "같은 음 중복" if iv == 0 else
            "옥타브" if abs(iv) == 12 else "배음(12도/2옥타브)" if abs(iv) in (19, 24) else
            "반음/온음 인접" if abs(iv) <= 2 else "기타 음정")
    return {"pitch": y.pitch, "velocity": y.velocity, "duration": round(y.duration, 3), "interval": iv, "kind": kind}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_ab(summary: pd.DataFrame, path: Path):
    levels = [("type", "유형까지 맞춘 F1"), ("note", "음표 단위 F1"), ("measure", "마디 단위 F1")]
    songs = [s for s in SONG_NAMES if s in set(summary.ref)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True, facecolor=SURFACE)
    x = np.arange(len(songs))
    w = 0.38
    for ax, (lvl, title) in zip(axes, levels):
        _style(ax)
        for i, cond in enumerate(["A", "B"]):
            vals = [summary[(summary.level == lvl) & (summary.kind == "all") & (summary.ref == s)
                            & (summary.cond == cond)].f1.iloc[0] for s in songs]
            bars = ax.bar(x + (i - 0.5) * w, vals, w, color=COLORS[cond], label=LABELS[cond],
                          edgecolor=SURFACE, linewidth=2)
            for b_, v in zip(bars, vals):
                ax.annotate(f"{v:.2f}", (b_.get_x() + b_.get_width() / 2, v), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([SONG_NAMES[s].replace(" (", "\n(").replace("클레멘티 ", "클레멘티\n") for s in songs],
                           fontsize=8)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 1.1)
    axes[0].set_ylabel("F1 (오류 10%·20% 케이스 합산)", fontsize=9, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle("실험 2: 전사 단계의 영향 (A 연주 MIDI vs B 오디오 전사)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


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
    timing = pd.read_csv(COLAB / "out" / "transcribed" / "timing.csv")

    counts, conf, tr_rows, missed_rows, spur_rows, case_rows = [], [], [], [], [], []
    for _, m in manifest.iterrows():
        cid, ref_name, rate = m.case_id, m.ref, m.rate
        ref = refs[ref_name]
        perf_a, perf_b_raw, labels = load_case(cid)

        pairs, missed, spurious, lag = match_transcription(perf_a, perf_b_raw)
        perf_b = relabel_b(perf_b_raw, pairs, spurious)
        tp, fn, fp = len(pairs), len(missed), len(spurious)
        devs = [y.onset - lag - x.onset for x, y in pairs]
        tr_rows.append({"case_id": cid, "ref": ref_name, "rate": rate, "n_perf": len(perf_a), "n_trans": len(perf_b),
                        "tp": tp, "fn": fn, "fp": fp, "lag_ms": round(lag * 1000, 1),
                        "onset_mae_ms": round(float(np.mean(np.abs(devs))) * 1000, 2) if devs else None})
        missed_rows += [{"ref": ref_name, **describe_missed(x, perf_a)} for x in missed]
        spur_rows += [{"ref": ref_name, **describe_spurious(y, perf_a)} for y in spurious]

        for cond, perf in (("A", perf_a), ("B", perf_b)):
            res = compare(ref, perf)
            for r in case_counts(res.results, labels):
                counts.append({"case_id": cid, "ref": ref_name, "rate": rate, "cond": cond, **r})
            for r in confusion_rows(res.results, labels):
                conf.append({"cond": cond, "rate": rate, **r})
            n_err = sum(x.kind != "correct" for x in res.results)
            case_rows.append({"case_id": cid, "ref": ref_name, "rate": rate, "cond": cond, "reported_errors": n_err,
                              "true_errors": len(labels), "minutes": max(e.offset for e in perf) / 60})

    counts, conf = pd.DataFrame(counts), pd.DataFrame(conf)
    tr, missed_df, spur_df = pd.DataFrame(tr_rows), pd.DataFrame(missed_rows), pd.DataFrame(spur_rows)
    cases = pd.DataFrame(case_rows)
    for name, df in [("counts", counts), ("transcription", tr), ("missed_notes", missed_df),
                     ("spurious_notes", spur_df), ("cases", cases)]:
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")

    err = counts[counts.rate > 0]
    summary = aggregate(err, ["level", "kind", "ref", "cond"])
    overall = aggregate(err, ["level", "kind", "cond"])
    summary.to_csv(OUT / "summary.csv", index=False)
    plot_ab(summary, OUT / "f1_a_vs_b.png")

    # 전사 정확도
    tr_song = tr.groupby("ref")[["tp", "fn", "fp"]].sum()
    tr_song["precision"] = (tr_song.tp / (tr_song.tp + tr_song.fp)).round(4)
    tr_song["recall"] = (tr_song.tp / (tr_song.tp + tr_song.fn)).round(4)
    tr_song["f1"] = (2 * tr_song.precision * tr_song.recall / (tr_song.precision + tr_song.recall)).round(4)
    tr_song["onset_mae_ms"] = tr.groupby("ref").onset_mae_ms.mean().round(2)
    tr_song["lag_ms"] = tr.groupby("ref").lag_ms.median()
    tr_song = tr_song.reset_index()

    # 오류 없는 연주에서 잘못 보고한 오류 수 (오검출률)
    clean = cases[cases.rate == 0].groupby(["ref", "cond"]).agg(
        cases=("case_id", "count"), reported=("reported_errors", "sum"), minutes=("minutes", "sum")).reset_index()
    clean["per_minute"] = (clean.reported / clean.minutes).round(2)

    def pv(level):
        s = summary[(summary.level == level) & (summary.kind == "all")]
        return s.pivot_table(index="ref", columns="cond", values="f1").reset_index()

    kinds = overall[(overall.level == "type") & (overall.kind != "all")].pivot_table(
        index="kind", columns="cond", values=["precision", "recall", "f1"]).round(3)
    kinds.columns = [f"{a}_{b}" for a, b in kinds.columns]
    order = ["correct", "pitch", "missing", "extra", "early", "late"]
    cm_b = pd.crosstab(conf[(conf.cond == "B") & (conf.rate > 0)].truth,
                       conf[(conf.cond == "B") & (conf.rate > 0)].pred).reindex(index=order, columns=order, fill_value=0)
    cm_b.to_csv(OUT / "confusion_B.csv")

    def share(df, col):
        if df.empty:
            return pd.DataFrame(columns=[col, "count", "share"])
        s = df[col].value_counts().rename("count").reset_index()
        s["share"] = (s["count"] / s["count"].sum()).round(3)
        return s

    tim = timing[timing.ok]
    md = [
        "# 실험 2 결과: 오디오 전사 단계의 영향",
        "",
        f"- 케이스 {len(manifest)}개: 곡/구간 {manifest.ref.nunique()}개 × (오류 0% 3개 + 10% 8개 + 20% 8개), 템포 0.85~1.25배",
        "- 오디오: FluidSynth + FluidR3_GM 그랜드 피아노 (리버브/코러스 끔, 페달 없음), 전사: Transkun 2.0.1 (Colab T4 GPU)",
        f"- 전사 시간: 평균 {tim.transcribe_sec.mean():.1f}s/곡 (오디오 평균 {tim.audio_sec.mean():.1f}s, 곡마다 모델 로딩 포함)",
        f"- 전사 정확도 판정: 같은 음높이 + onset {int(ONSET_TOL * 1000)}ms 이내 (전역 지연 보정 후)",
        "",
        "## 1. 전사 자체의 정확도 (연주 MIDI vs 전사 MIDI)",
        to_md(tr_song),
        "",
        "## 2. 오류 검출 성능: A(연주 MIDI) vs B(오디오 전사) — 오류 10%·20% 케이스",
        "",
        "### 유형까지 맞춘 F1", to_md(pv("type")), "",
        "### 음표 단위 F1", to_md(pv("note")), "",
        "### 마디 단위 F1", to_md(pv("measure")), "",
        "### 오류 유형별 (전체 곡 합산)", to_md(kinds.reset_index()), "",
        "## 3. 오류 없는 연주에서의 오검출",
        to_md(clean), "",
        "## 4. 전사 오류 분석",
        "",
        f"### 놓친 음 ({len(missed_df)}개)",
        "",
        "화음 안 여부", to_md(share(missed_df, "in_chord")), "",
        "음역", to_md(share(missed_df, "register")), "",
        "0.5초 안 같은 음 반복 여부", to_md(share(missed_df, "repeated_within_0.5s")), "",
        f"### 잘못 생긴 음 ({len(spur_df)}개)",
        to_md(share(spur_df, "kind")), "",
        "## 5. B 조건 혼동 행렬 (행 = 정답, 열 = 예측)",
        to_md(cm_b.reset_index().rename(columns={"truth": "정답 \\ 예측"})), "",
        "![a vs b](f1_a_vs_b.png)",
    ]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))
    print(f"\ndone in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
