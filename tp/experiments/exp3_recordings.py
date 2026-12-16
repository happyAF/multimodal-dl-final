"""실험 3: 실제 녹음 (스마트폰) -> Transkun 전사 -> 악보 대비 오류 검출.

입력
- data/recordings/takes.json        : 연주별 구간(도돌이표 펼치기)과 정답(확인된 악보와 다른 곳)
- data/recordings/transcribed/*.mid : notebooks/colab_recordings.ipynb 전사 결과
비교 조건
- raw   : 실험 1·2 와 같은 설정 (속도 필터·마지막 음 예외 없음)
- final : 실제 녹음용 설정 (min_velocity=10, 마지막 음 타이밍 판정 안 함)
출력: experiments/results/exp3/ (summary.md, <take>_notes.csv, <take>.html 악보 결과, <take>_tempo.png)

실행: uv run python experiments/exp3_recordings.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pretty_midi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compare import compare  # noqa: E402
from src.events import load_midi  # noqa: E402
from src.score import ScoreRenderer, load_score, source_id, unroll  # noqa: E402

SCORE = ROOT / "data/scores/clementi-sonatina-op36no1-1st.mxl"
REC = ROOT / "data/recordings"
OUT = ROOT / "experiments/results/exp3"
SETTINGS = {"raw": {}, "final": {"min_velocity": 10, "free_final_timing": True}}
KIND_KO = {"pitch": "음정", "missing": "빠뜨림", "extra": "추가음", "early": "빠름", "late": "늦음"}
KIND_COLOR = {"pitch": "#d03b3b", "missing": "#8a5cd6", "extra": "#1baf7a", "early": "#eb6834", "late": "#2a78d6"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def name(p: int) -> str:
    return pretty_midi.note_number_to_name(p)


def evaluate(results, truth_ids: set[str]) -> dict:
    flagged = {x.ref.id if x.ref else f"perf:{x.perf.id}": x.kind for x in results if x.kind != "correct"}
    tp = len(set(flagged) & truth_ids)
    fp = len(set(flagged) - truth_ids)
    fn = len(truth_ids - set(flagged))
    return {"flagged": len(flagged), "tp": tp, "fp": fp, "fn": fn}


def tempo_plot(res, ref, path: Path, sections):
    """악보 진행(마디) 대비 실제 템포 (BPM) — 연주 흐름 시각화."""
    data = load_score(SCORE)
    bpm0 = data.tempo_map.segments[0][1] if data.tempo_map.segments else 120
    on = np.array(sorted({e.onset for e in ref}))
    t = np.linspace(on[0], on[-1], 400)
    slope = np.array([res.time_map.slope(x) for x in t])
    bpm = bpm0 / np.clip(slope, 1e-3, None)
    fig, ax = plt.subplots(figsize=(11, 3), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(t, bpm, color="#2a78d6", linewidth=1.6)
    ax.axhline(bpm0, color=INK2, linestyle="--", linewidth=1)
    ax.text(t[-1], bpm0, f" 악보 ♩={bpm0:.0f}", va="center", fontsize=8, color=INK2)
    ax.set_ylim(min(bpm.min(), bpm0) - 8, max(bpm.max(), bpm0) + 14)
    # 구간 경계
    bounds, labels = [], []
    for k, (a, b) in enumerate(sections):
        ev = [e for e in ref if e.id.startswith(f"{k}.")]
        bounds.append(min(e.onset for e in ev))
        labels.append(f"{a}~{b}마디")
    for x0, lab in zip(bounds, labels):
        ax.axvline(x0, color=GRID, linewidth=1)
        ax.text(x0, ax.get_ylim()[1], f" {lab}", va="top", fontsize=8, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel("악보 시간축 (초, 악보 템포 기준)", fontsize=8, color=INK2)
    ax.set_ylabel("연주 템포 (BPM)", fontsize=8, color=INK2)
    ax.set_title("실제 연주 템포 흐름 (정렬 결과의 국소 기울기)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return float(np.median(bpm)), float(bpm.min()), float(bpm.max())


def score_html(take: str, desc: str, res, ref, truth: dict, tempo_png: str, stats: dict, path: Path):
    """악보 위에 검출 결과 표시 (반복 구간은 어느 회차든 오류면 표시)."""
    data = load_score(SCORE)
    r = ScoreRenderer(SCORE, data=None, options={"pageWidth": 2200, "scale": 38})
    link = r.link(data.events)
    colors, rows = {}, []
    for x in res.results:
        if x.kind == "correct":
            continue
        if x.ref is not None:
            vid = link.get(source_id(x.ref.id))
            if vid:
                colors[vid] = KIND_COLOR[x.kind]
        k = x.ref.id.split(".")[0] if x.ref else "-"
        played = name(x.perf.pitch) if x.perf else "—"
        expect = name(x.ref.pitch) if x.ref else "—"
        known = truth.get(x.ref.id, "") if x.ref else ""
        verdict = "✔ 악보와 다르게 친 곳 (확인됨)" if known else "✘ 오검출"
        dev = f"{x.deviation * 1000:+.0f}ms" if x.deviation is not None else ""
        rows.append(f"<tr><td><span class='tag' style='background:{KIND_COLOR[x.kind]}'>{KIND_KO[x.kind]}</span></td>"
                    f"<td>{x.measure}</td><td>{'' if x.beat is None else f'{x.beat:g}'}</td><td>{int(k) + 1 if k != '-' else '-'}회차</td>"
                    f"<td>{expect}</td><td>{played}</td><td>{dev}</td><td>{verdict}</td></tr>")
    css = " ".join(f"g#{v}, g#{v} * {{ fill:{c}; stroke:{c}; }}" for v, c in colors.items())
    svg = "".join(r.svg_pages())
    legend = " ".join(f"<span class='tag' style='background:{c}'>{KIND_KO[k]}</span>" for k, c in KIND_COLOR.items())
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>연주 분석 {take}</title>
<style>
:root {{ --bg:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; --card:#fff; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#16161a; --ink:#f2f2f0; --ink2:#b5b4ae; --line:#34343a; --card:#1f1f24; }} }}
body {{ background:var(--bg); color:var(--ink); font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif; margin:0; padding:16px; line-height:1.5; }}
main {{ max-width:1100px; margin:0 auto; }} h1 {{ font-size:1.35rem; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin:16px 0; overflow-x:auto; }}
.stats {{ display:flex; gap:12px; flex-wrap:wrap; }} .stat {{ border:1px solid var(--line); border-radius:8px; padding:8px 12px; min-width:110px; }}
.stat b {{ display:block; font-size:1.4rem; }} .stat span {{ color:var(--ink2); font-size:.85rem; }}
.score {{ background:#fff; border-radius:6px; }} .score svg {{ width:100%; height:auto; }}
table {{ border-collapse:collapse; width:100%; font-size:.92rem; }} td, th {{ border-bottom:1px solid var(--line); padding:5px 8px; text-align:left; }}
.tag {{ display:inline-block; padding:0 .45em; border-radius:4px; color:#fff; font-size:.85em; }}
img {{ max-width:100%; }} .muted {{ color:var(--ink2); font-size:.9rem; }}
{css}
</style></head><body><main>
<h1>연주 분석: {take}</h1><p class="muted">{html.escape(desc)}</p>
<section class="card stats">
<div class="stat"><span>기준 음표</span><b>{stats['ref']}</b></div>
<div class="stat"><span>전사된 음표</span><b>{stats['perf']}</b></div>
<div class="stat"><span>맞게 친 음</span><b>{stats['correct']}</b></div>
<div class="stat"><span>지적된 곳</span><b>{stats['flagged']}</b></div>
<div class="stat"><span>중앙 템포</span><b>♩={stats['bpm']:.0f}</b></div>
</section>
<section class="card"><h2>지적된 곳</h2>
<table><tr><th>유형</th><th>마디</th><th>박</th><th>회차</th><th>악보</th><th>연주</th><th>타이밍</th><th>판정</th></tr>
{''.join(rows) or '<tr><td colspan=8>없음</td></tr>'}</table></section>
<section class="card"><h2>악보 위 표시</h2><p class="muted">{legend} · 반복 구간은 어느 회차든 지적되면 표시</p>
<div class="score">{svg}</div></section>
<section class="card"><img src="{tempo_png}" alt="연주 템포 흐름"></section>
</main></body></html>"""
    path.write_text(page, encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in installed][:1] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    OUT.mkdir(parents=True, exist_ok=True)

    takes = json.loads((REC / "takes.json").read_text(encoding="utf-8"))
    info = json.loads((REC / "transcribed/info.json").read_text(encoding="utf-8"))
    full = load_score(SCORE).events
    rows, md_take = [], []
    for take, meta in takes.items():
        mid = REC / "transcribed" / f"{take}.mid"
        if not mid.exists():
            print("skip (no transcription)", take)
            continue
        sections = [tuple(s) for s in meta["sections"]]
        ref = unroll(full, sections)
        perf = load_midi(mid, annotate=False)
        truth = {t["ref_id"]: t["note"] for t in meta["truth"]}
        for setting, kw in SETTINGS.items():
            res = compare(ref, perf, **kw)
            ev = evaluate(res.results, set(truth))
            c = res.counts
            minutes = info.get(take, {}).get("seconds", max(e.offset for e in perf)) / 60
            rows.append({"take": take, "setting": setting, "ref": len(ref), "perf": len(perf), **c, **ev,
                         "fp_per_min": round(ev["fp"] / minutes, 2)})
            if setting == "final":
                res.table().to_csv(OUT / f"{take}_notes.csv", index=False, encoding="utf-8-sig")
                bpm_med, bpm_lo, bpm_hi = tempo_plot(res, ref, OUT / f"{take}_tempo.png", sections)
                stats = {"ref": len(ref), "perf": len(perf), "correct": c["correct"], "flagged": ev["flagged"], "bpm": bpm_med}
                score_html(take, meta["description"], res, ref, truth, f"{take}_tempo.png", stats, OUT / f"{take}.html")
                devs = np.array([abs(x.deviation) for x in res.results if x.kind == "correct" and x.deviation is not None])
                md_take.append(f"- **{take}**: 녹음 {minutes * 60:.0f}s, 중앙 템포 ♩={bpm_med:.0f} (범위 {bpm_lo:.0f}~{bpm_hi:.0f}), "
                               f"맞게 친 음의 |타이밍 편차| 중앙값 {np.median(devs) * 1000:.0f}ms / 95% {np.percentile(devs, 95) * 1000:.0f}ms")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    cols = ["take", "setting", "ref", "perf", "correct", "pitch", "missing", "extra", "early", "late",
            "flagged", "tp", "fp", "fn", "fp_per_min"]
    tbl = df[cols]
    md = ["# 실험 3 결과: 실제 녹음 (스마트폰) 오류 검출", "",
          "- 설정 raw = 실험 1·2 와 같은 설정, final = 실제 녹음용 (셈여림 10 미만 전사음 제거 + 마지막 음 타이밍 판정 안 함)",
          "- 정답(tp) = 연주자가 악보와 다르게 친 것으로 확인된 곳 (`data/recordings/takes.json`)", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols),
          *["| " + " | ".join(str(v) for v in r) + " |" for r in tbl.itertuples(index=False)], "",
          *md_take, "",
          "악보 위 결과: `" + "`, `".join(f"{t}.html" for t in df["take"].unique()) + "`", ""]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
