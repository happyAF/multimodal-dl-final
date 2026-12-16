"""실험 4 (Phase 7): 틀린 판정 원인 분석 + 대표 사례 그림.

데이터: 실험 3b 와 같은 방식 (take01 실제 연주 전사에 오류 10%·20% 주입, 각 20케이스)
각 정답 라벨과 각 오검출을 원인별로 분류
- 병합      : 빠뜨림 + 근처 추가음 -> '음정' 하나로 판정 (또는 그 반대)
- 큰 음정차 : 옥타브 등 음정 오류가 빠뜨림 + 추가음으로 쪼개짐
- 같은 음 반복 : 0.5s 안에 같은 음높이가 또 있음 (어느 음이 빠졌는지 모호)
- 화음      : 같은 시각에 다른 음이 있음
- 기타
병합 사례는 '빠진 음의 원래 시각'과 '추가음 시각'의 차이·음높이 차이를 측정
-> 둘이 거의 같은 시각이면 실제로는 '틀린 음'과 구별 불가능 (정답 정의의 문제)

전사 단계 오류 사례: 실험 2b phone 조건 (배음 허위음)

실행: uv run python experiments/exp4_error_analysis.py
출력: experiments/results/exp4/
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.compare import compare  # noqa: E402
from src.events import load_midi  # noqa: E402
from src.score import load_score, unroll  # noqa: E402
from src.synth import SynthConfig, inject_errors  # noqa: E402

SCORE = ROOT / "data/scores/clementi-sonatina-op36no1-1st.mxl"
REC = ROOT / "data/recordings"
OUT = ROOT / "experiments/results/exp4"
OPTS = {"min_velocity": 10, "free_final_timing": True}
KIND_KO = {"correct": "맞음", "pitch": "음정", "missing": "빠뜨림", "extra": "추가음", "early": "빠름", "late": "늦음"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C_PITCH, C_NOTE, C_TIME, C_OK, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2", "#7d7c77"
KCOL = {"correct": C_OK, "pitch": C_PITCH, "missing": C_NOTE, "extra": C_NOTE, "early": C_TIME, "late": C_TIME}


def setup_fonts():
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in installed][:1] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def ref_context(ref):
    on = np.array([e.onset for e in ref])
    pitch = np.array([e.pitch for e in ref])
    idx = {e.id: i for i, e in enumerate(ref)}

    def in_chord(e):
        return int(np.sum(np.abs(on - e.onset) < 0.05)) > 1

    def repeated(e):
        m = (pitch == e.pitch) & (np.abs(on - e.onset) < 0.5) & (np.abs(on - e.onset) > 0.05)
        return bool(m.any())

    return idx, in_chord, repeated


def analyse_case(ref, perf_new, labels, res, ctx, tm):
    _, in_chord, repeated = ctx
    by_ref = {x.ref.id: x for x in res.results if x.ref is not None}
    by_perf = {x.perf.id: x for x in res.results if x.perf is not None}
    ref_by_id = {e.id: e for e in ref}
    perf_by_id = {e.id: e for e in perf_new}
    extras = [l for l in labels if l.kind == "extra"]
    rows = []
    truth_keys = set()
    for l in labels:
        if l.kind == "extra":
            x = by_perf.get(l.perf_id)
            truth_keys.add(("perf", l.perf_id))
            pred = x.kind if x else "correct"
            r = x.ref if x and x.ref is not None else None
            e_perf = perf_by_id[l.perf_id]
            row = {"truth": "extra", "pred": pred, "pitch": e_perf.pitch, "t": e_perf.onset}
            if pred == "pitch" and r is not None:
                row.update(partner_dt_ms=(e_perf.onset - tm(r.onset)) * 1000, partner_dp=e_perf.pitch - r.pitch)
        else:
            x = by_ref.get(l.ref_id)
            r = ref_by_id[l.ref_id]
            truth_keys.add(("ref", l.ref_id))
            pred = x.kind if x else "correct"
            row = {"truth": l.kind, "pred": pred, "pitch": r.pitch, "t": float(tm(r.onset)),
                   "in_chord": in_chord(r), "repeated": repeated(r), "detail": l.detail}
            if l.kind == "missing" and pred == "pitch" and x.perf is not None:
                row.update(partner_dt_ms=(x.perf.onset - tm(r.onset)) * 1000, partner_dp=x.perf.pitch - r.pitch)
        rows.append(row)
    # 오검출: 정답에 없는 지적
    fps = []
    for x in res.results:
        if x.kind == "correct":
            continue
        key = ("ref", x.ref.id) if x.kind != "extra" else ("perf", x.perf.id)
        if key in truth_keys:
            continue
        # 병합의 짝: 예측 pitch 인데 정답은 missing(ref)+extra(perf) -> ref 키가 정답이면 위에서 제외됨
        fps.append({"pred": x.kind, "measure": x.measure,
                    "in_chord": in_chord(x.ref) if x.ref is not None else None,
                    "repeated": repeated(x.ref) if x.ref is not None else None})
    return rows, fps


def cause(row) -> str:
    t, p = row["truth"], row["pred"]
    if t == p:
        return "정답"
    if (t in ("missing", "extra")) and p == "pitch":
        return "병합 (빠뜨림+추가음 → 음정)"
    if t == "pitch" and p in ("missing", "extra"):
        return "쪼개짐 (음정 → 빠뜨림+추가음)"
    if row.get("repeated"):
        return "같은 음 반복"
    if row.get("in_chord"):
        return "화음"
    if p == "correct":
        return "놓침 (기타)"
    return f"유형 혼동 ({KIND_KO[t]}→{KIND_KO[p]})"


def piano_roll(ax, ref, perf, res, tm, t0, t1, title, note=None):
    """정적 피아노롤: 악보 음 = 테두리 (연주 시간축), 친 음 = 채움 (판정 색)."""
    status = {x.perf.id: x.kind for x in res.results if x.perf is not None}
    missing = {x.ref.id for x in res.results if x.kind == "missing"}
    refs = [e for e in ref if tm(e.offset) > t0 and tm(e.onset) < t1]
    perfs = [e for e in perf if e.offset > t0 and e.onset < t1]
    ps = [e.pitch for e in refs + perfs]
    lo, hi = min(ps) - 2, max(ps) + 2
    for e in perfs:
        k = status.get(e.id, "extra")
        ax.add_patch(plt.Rectangle((e.onset, e.pitch - 0.32), e.duration, 0.64, color=KCOL[k], zorder=3, linewidth=0))
    for e in refs:
        a, b = float(tm(e.onset)), float(tm(e.offset))
        miss = e.id in missing
        ax.add_patch(plt.Rectangle((a, e.pitch - 0.45), b - a, 0.9, fill=miss, facecolor=C_NOTE if miss else "none",
                                   alpha=0.25 if miss else 1, edgecolor=C_NOTE if miss else C_REF,
                                   linestyle="--" if miss else "-", linewidth=1.1, zorder=2))
        if miss:
            ax.add_patch(plt.Rectangle((a, e.pitch - 0.45), b - a, 0.9, fill=False, edgecolor=C_NOTE,
                                       linestyle="--", linewidth=1.1, zorder=4))
    ax.set_xlim(t0, t1)
    ax.set_ylim(lo, hi)
    yt = [p for p in range(lo, hi + 1) if p % 12 in (0, 7)]
    ax.set_yticks(yt)
    ax.set_yticklabels([["C", "", "", "", "", "", "", "G"][p % 12 if p % 12 < 8 else 0] + str(p // 12 - 1) for p in yt],
                       fontsize=8)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6, zorder=0)
    ax.set_xlabel("녹음 시간 (초)", fontsize=8, color=INK2)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    if note:
        ax.text(0.01, -0.3, note, transform=ax.transAxes, fontsize=8, color=INK2, va="top")


def legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor="none", edgecolor=C_REF, label="악보 음 (테두리)"),
            Patch(facecolor=C_OK, label="맞게 친 음"), Patch(facecolor=C_PITCH, label="음정 오류로 판정"),
            Patch(facecolor=C_NOTE, label="추가음 / 빠진 자리(점선)"), Patch(facecolor=C_TIME, label="빠름·늦음")]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    setup_fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((REC / "takes.json").read_text(encoding="utf-8"))["take01"]
    ref = unroll(load_score(SCORE).events, [tuple(s) for s in meta["sections"]])
    perf = [e for e in load_midi(REC / "transcribed/take01.mid", annotate=False) if e.velocity >= 10]
    base = compare(ref, perf, **OPTS)
    tm = base.time_map
    last = max(e.onset for e in ref)
    matched = {x.ref.id: x.perf for x in base.results if x.kind == "correct" and abs(x.ref.onset - last) > 1e-6}
    ctx = ref_context(ref)

    def run(interval_penalty):
        rows, fps, cases = [], [], []
        for rate in (0.1, 0.2):
            for k in range(20):
                rng = np.random.default_rng(1000 * int(rate * 100) + k)
                new, labels = inject_errors(ref, perf, matched, tm, SynthConfig(error_rate=rate), rng)
                res = compare(ref, new, interval_penalty=interval_penalty, **OPTS)
                r, f = analyse_case(ref, new, labels, res, ctx, res.time_map)
                for x in r:
                    x.update(rate=rate, case=k)
                rows += r
                fps += [{**x, "rate": rate, "case": k} for x in f]
                cases.append((rate, k, new, labels, res))
        d = pd.DataFrame(rows)
        d["cause"] = d.apply(cause, axis=1)
        return d, fps, cases

    # 분석은 개선 전(interval_penalty=0) 기준, 개선 후(기본값 0.6)와 비교
    df, fps, cases = run(0.0)
    df_after, fps_after, _ = run(0.6)
    fp = pd.DataFrame(fps)
    df.to_csv(OUT / "labels.csv", index=False, encoding="utf-8-sig")
    fp.to_csv(OUT / "false_alarms.csv", index=False, encoding="utf-8-sig")

    n = len(df)
    by_cause = df.cause.value_counts().rename_axis("원인").reset_index(name="개수")
    by_cause["비율"] = (by_cause["개수"] / n).round(3)
    after = df_after.cause.value_counts().rename_axis("원인").reset_index(name="개선 후")
    by_cause = by_cause.merge(after, on="원인", how="outer").fillna(0)
    by_cause[["개수", "개선 후"]] = by_cause[["개수", "개선 후"]].astype(int)
    by_cause = by_cause.sort_values("개수", ascending=False).rename(columns={"개수": "개선 전"})
    merged = df[df.cause.str.startswith("병합")].copy()
    merged["abs_dt"] = merged.partner_dt_ms.abs()
    merged["abs_dp"] = merged.partner_dp.abs()
    bins = [0, 50, 120, 250, 400, 10_000]
    dt_hist = pd.cut(merged.abs_dt, bins, right=False, labels=["<50ms", "50~120", "120~250", "250~400", "≥400"]).value_counts().sort_index()
    dp_hist = merged.abs_dp.value_counts().sort_index()
    errs_wo_merge = df[~df.cause.isin(["정답"]) & ~df.cause.str.startswith("병합")]

    # 병합을 '틀린 음'으로 인정하면 (정답 정의를 바꾸면) 유형 recall 이 어떻게 되나
    strict = (df.truth == df.pred).mean()
    strict_after = (df_after.truth == df_after.pred).mean()
    lenient = ((df.truth == df.pred) | df.cause.str.startswith("병합")).mean()

    # ---------- 그림 1: 원인 분포 ----------
    fig, ax = plt.subplots(figsize=(8, 3.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    bc = by_cause[by_cause["원인"] != "정답"].rename(columns={"개선 전": "개수"})
    y = np.arange(len(bc))[::-1]
    ax.barh(y, bc["개수"], 0.6, color=C_PITCH, edgecolor=SURFACE)
    for yy, v in zip(y, bc["개수"]):
        ax.text(v + 2, yy, str(v), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(bc["원인"], fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"유형까지 맞히지 못한 정답 라벨의 원인 (전체 {n}개 중 {n - int((df.cause == '정답').sum())}개)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "causes.png", dpi=160)
    plt.close(fig)

    # ---------- 그림 2: 대표 사례 피아노롤 ----------
    def find_case(pred_fn):
        for rate, k, new, labels, res in cases:
            sub = df[(df.rate == rate) & (df.case == k)]
            hit = sub[pred_fn(sub)]
            if len(hit):
                return new, res, hit.iloc[0]
        return None

    examples = []
    ex = find_case(lambda s: s.cause.str.startswith("병합") & (s.partner_dt_ms.abs() < 60))
    if ex:
        new, res, row = ex
        examples.append((new, res, row.t, "① 병합: 빠진 음 자리에 다른 음이 거의 같은 시각에 추가됨",
                         f"정답 = 빠뜨림 + 추가음, 판정 = 음정 오류 (시각 차 {abs(row.partner_dt_ms):.0f}ms) → 듣기에는 '틀린 음'과 같음"))
    ex = find_case(lambda s: s.cause.str.startswith("병합") & (s.partner_dt_ms.abs() > 150))
    if ex:
        new, res, row = ex
        examples.append((new, res, row.t, "② 병합: 추가음이 빠진 음과 떨어져 있는데도 짝지어짐",
                         f"시각 차 {abs(row.partner_dt_ms):.0f}ms, 음높이 차 {abs(row.partner_dp):.0f}반음 → 음높이 차에 비례한 짝짓기 비용으로 개선 (interval_penalty)"))
    ex = find_case(lambda s: s.cause.str.startswith("쪼개짐") & (s.detail.astype(str).str.lstrip("+-").isin(["12"])))
    ex = ex or find_case(lambda s: s.cause.str.startswith("쪼개짐"))
    if ex:
        new, res, row = ex
        big = str(row.detail).lstrip("+-") == "12"
        examples.append((new, res, row.t,
                         "③ 쪼개짐: 옥타브 음정 오류가 빠뜨림 + 추가음으로 판정" if big else
                         "③ 쪼개짐: 음정 오류 음이 이웃 음과 짝지어져 빠뜨림 + 타이밍 오류로 판정",
                         f"음정 변화 {row.detail}반음 → " + ("음높이 차 벌점이 '짝 없음' 비용보다 큼" if big else
                         "바뀐 음이 근처 같은 음높이의 다른 음표와 더 싸게 짝지어짐 (촘촘한 구간)")))
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 2.9 * len(examples)), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, (new, res, t, title, note) in zip(axes, examples):
        piano_roll(ax, ref, new, res, res.time_map, t - 1.6, t + 1.6, title, note)
        ax.axvline(t, color=INK, linestyle=":", linewidth=1, zorder=5)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
    fig.savefig(OUT / "cases.png", dpi=160)
    plt.close(fig)

    # ---------- 그림 3: 실제 녹음 성공 사례 + 전사 실패 사례 ----------
    figs = []
    x0 = next(x for x in base.results if x.kind == "pitch")
    figs.append((ref, perf, base, base.time_map, x0.perf.onset,
                 "④ 실제 녹음 take01: 15마디 왼손 D2 대신 G2 (연주자가 원래 이렇게 치는 곳)",
                 "주변 음은 모두 맞음(회색), 다르게 친 음만 음정 오류(파랑)로 정확히 찾음"))
    phone = ROOT / "data/colab/out/degraded/phone/clementi_m1-8__r00__00.mid"
    if phone.exists():
        ref8 = load_score(SCORE, measures=(1, 8)).events
        clean = load_midi(ROOT / "data/colab/in/clementi_m1-8__r00__00.mid", annotate=False)
        ph = load_midi(phone, annotate=False)
        res_c = compare(ref8, clean)
        res_p = compare(ref8, ph)
        bad = [x for x in res_p.results if x.kind != "correct"]
        if bad:
            t = bad[0].perf.onset if bad[0].perf is not None else float(res_p.time_map(bad[0].ref.onset))
            figs.append((ref8, ph, res_p, res_p.time_map, t,
                         "⑤ 전사 실패 (실험 2b 스마트폰 흉내): 틀리지 않은 연주인데 지적이 생김",
                         f"이 연주에서 지적 {len(bad)}개, 같은 연주의 MIDI 직접 비교는 "
                         f"{sum(x.kind != 'correct' for x in res_c.results)}개 → 왜곡이 만든 옥타브·배음 허위음"))
    fig, axes = plt.subplots(len(figs), 1, figsize=(10, 2.9 * len(figs)), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, (r_, p_, res_, tm_, t, title, note) in zip(axes, figs):
        piano_roll(ax, r_, p_, res_, tm_, t - 1.6, t + 1.6, title, note)
        ax.axvline(t, color=INK, linestyle=":", linewidth=1, zorder=5)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.5)
    fig.savefig(OUT / "real_cases.png", dpi=160)
    plt.close(fig)

    def md_table(d: pd.DataFrame) -> str:
        cols = list(d.columns)
        return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                         ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)])

    fp_cause = Counter("화음" if r.get("in_chord") else "같은 음 반복" if r.get("repeated") else "기타" for r in fps)
    md = [
        "# 실험 4 결과: 틀린 판정 원인 분석 (Phase 7)", "",
        f"- 데이터: take01 실제 연주 전사 + 오류 10%·20% 주입 각 20케이스 (실험 3b 와 같은 방식), 정답 라벨 {n}개",
        f"- 유형까지 맞힌 비율 (개선 전, interval_penalty=0) {strict:.3f} → 병합을 '틀린 음'으로 인정하면 {lenient:.3f}",
        f"- 개선: 음높이 차에 비례한 짝짓기 비용 (interval_penalty=0.6, 1~2반음은 벌점 없음) → 유형까지 맞힌 비율 {strict_after:.3f}",
        f"- 오검출 (정답에 없는 지적): 개선 전 {len(fps)} → 개선 후 {len(fps_after)}", "",
        "## 정답 라벨별 결과 원인", md_table(by_cause), "",
        "## 병합 사례: 빠진 음의 원래 시각과 추가음 시각의 차이", md_table(dt_hist.rename_axis("|시각 차|").reset_index(name="개수")), "",
        "## 병합 사례: 음높이 차 (반음)", md_table(dp_hist.rename_axis("|음높이 차|").reset_index(name="개수")), "",
        f"## 오검출 (정답에 없는 지적) {len(fp)}개", md_table(pd.DataFrame(fp_cause.most_common(), columns=["특징", "개수"])) if fps else "(없음)", "",
        "## 병합 외 실패", md_table(errs_wo_merge.groupby(["truth", "pred"]).size().reset_index(name="개수")) if len(errs_wo_merge) else "(없음)", "",
        "![causes](causes.png)", "", "![cases](cases.png)", "", "![real](real_cases.png)", "",
    ]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
