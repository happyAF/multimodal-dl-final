"""연주 피드백 보고서 (Phase 6): 악보 + 연주(전사 MIDI) -> 하나의 HTML 파일.

화면 구성
- 요약 숫자 (정확도, 지적 수, 확인 필요 수, 템포)
- 악보 위 지적 음표 색 표시 (회차 선택 / 유형 필터), 음표 클릭 -> 상세
- 지적 목록: 클릭하면 악보 위치 강조 + 피아노롤 이동 + (녹음이 있으면) 그 부분 재생
- 피아노롤: 악보 음(테두리) vs 실제 친 음(채움)을 연주 시간축에 겹쳐 그림
- 마디별 지적 수 / 연주 템포 흐름 (마우스 올리면 값 표시)
- "확인 필요": 전사 오류일 가능성이 있는 지적 (약한 음, 옥타브·배음 관계, 허용 오차 경계의 타이밍)

사용법
  uv run python -m src.report SCORE PERF.mid [--sections 1 15 1 15 16 38 16 38] [--audio REC.m4a]
                              [--title 제목] [--out report.html]
"""

from __future__ import annotations

import argparse
import html
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.compare import CompareResult, compare
from src.events import NoteEvent, load_midi
from src.score import ScoreRenderer, load_score, source_id, unroll

KIND_KO = {"pitch": "음정", "missing": "빠뜨림", "extra": "추가음", "early": "빠름", "late": "늦음"}
KIND_GROUP = {"pitch": "pitch", "missing": "note", "extra": "note", "early": "timing", "late": "timing"}
PITCH_KO = {0: "도", 1: "도#", 2: "레", 3: "레#", 4: "미", 5: "파", 6: "파#", 7: "솔", 8: "솔#", 9: "라", 10: "라#", 11: "시"}
LETTER = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def pitch_name(p: int) -> str:
    return f"{LETTER[p % 12]}{p // 12 - 1}"


@dataclass
class ReportOptions:
    timing_tol: float = 0.12
    min_velocity: int = 10
    free_final_timing: bool = True
    weak_velocity: int = 30        # 이보다 약한 추가음/음정 오류 -> 확인 필요
    borderline: float = 1.3        # |편차| < borderline x timing_tol 인 타이밍 지적 -> 확인 필요


def uncertain_reason(x, opts: ReportOptions) -> str:
    """전사 오류 등으로 잘못 지적했을 가능성이 있는 경우 그 이유 (없으면 빈 문자열)."""
    if x.kind in ("extra", "pitch") and x.perf is not None and x.perf.velocity < opts.weak_velocity:
        return "아주 약하게 전사된 음 (전사 허위음일 수 있음)"
    if x.kind == "pitch" and x.ref is not None and x.perf is not None:
        iv = abs(x.perf.pitch - x.ref.pitch)
        if iv in (12, 19, 24):
            return "옥타브·배음 관계 (전사가 배음을 잘못 잡았을 수 있음)"
    if x.kind in ("early", "late") and x.deviation is not None and abs(x.deviation) < opts.borderline * opts.timing_tol:
        return "허용 오차 경계 근처의 타이밍"
    return ""


def build_data(ref: Sequence[NoteEvent], perf: Sequence[NoteEvent], res: CompareResult, link: dict[str, str],
               opts: ReportOptions, sections=None) -> dict:
    tm = res.time_map
    pass_of = (lambda e: int(e.id.split(".")[0])) if sections else (lambda e: 0)
    ref_rows = [{"id": e.id, "p": e.pitch, "t0": round(float(tm(e.onset)), 3), "t1": round(float(tm(e.offset)), 3),
                 "m": e.measure, "pass": pass_of(e)} for e in ref]
    perf_rows = [{"id": e.id, "p": e.pitch, "t0": round(e.onset, 3), "t1": round(e.offset, 3), "v": e.velocity}
                 for e in perf]
    status = {}
    items = []
    for x in res.results:
        if x.perf is not None:
            status[x.perf.id] = x.kind
        if x.kind == "correct":
            continue
        why = uncertain_reason(x, opts)
        t = x.perf.onset if x.perf is not None else float(tm(x.ref.onset))
        items.append({
            "kind": x.kind, "ko": KIND_KO[x.kind], "group": KIND_GROUP[x.kind],
            "m": x.measure, "beat": x.beat, "pass": pass_of(x.ref) if x.ref is not None else _pass_at(ref, tm, t, pass_of),
            "ref": x.ref.id if x.ref else None, "perf": x.perf.id if x.perf else None,
            "vid": link.get(source_id(x.ref.id)) if x.ref is not None else _nearest_vid(ref, tm, t, link),
            "expect": pitch_name(x.ref.pitch) if x.ref else None,
            "expect_ko": PITCH_KO[x.ref.pitch % 12] if x.ref else None,
            "played": pitch_name(x.perf.pitch) if x.perf else None,
            "played_ko": PITCH_KO[x.perf.pitch % 12] if x.perf else None,
            "hand": ("오른손" if x.ref.track == 0 else "왼손") if x.ref is not None else None,
            "dev": None if x.deviation is None else round(x.deviation * 1000),
            "t": round(t, 3), "uncertain": why,
        })
    for r in perf_rows:
        r["k"] = status.get(r["id"], "extra")

    # 템포 흐름: 연주 시간축 위 BPM
    data_score_bpm = None
    on = np.array(sorted({e.onset for e in ref}))
    tq = np.linspace(on[0], on[-1], 300)
    tempo = []
    return {
        "ref": ref_rows, "perf": perf_rows, "items": items,
        "passes": _pass_info(ref, tm, sections),
        "tq": [round(float(tm(t)), 3) for t in tq], "slope": [round(float(tm.slope(t)), 4) for t in tq],
        "n_ref": len(ref), "n_perf": len(perf),
        "n_correct": sum(1 for x in res.results if x.kind == "correct" and x.ref is not None),
        "measures": sorted({e.measure for e in ref if e.measure is not None}),
        "timing_tol_ms": round(opts.timing_tol * 1000),
    }


def _pass_info(ref, tm, sections):
    if not sections:
        return [{"label": "전체", "t0": round(float(tm(min(e.onset for e in ref))), 2)}]
    out = []
    for k, (a, b) in enumerate(sections):
        ev = [e for e in ref if e.id.startswith(f"{k}.")]
        out.append({"label": f"{k + 1}회차 · {a}~{b}마디", "t0": round(float(tm(min(e.onset for e in ev))), 2)})
    return out


def _pass_at(ref, tm, t, pass_of):
    best = min(ref, key=lambda e: abs(float(tm(e.onset)) - t))
    return pass_of(best)


def _nearest_vid(ref, tm, t, link):
    """추가음: 가장 가까운 악보 음표 위치에 표시."""
    best = min(ref, key=lambda e: abs(float(tm(e.onset)) - t))
    return link.get(source_id(best.id))


def render(score_path, perf_path, sections=None, audio: Path | None = None, title: str | None = None,
           out: Path = Path("report.html"), opts: ReportOptions | None = None, bpm: float | None = None) -> Path:
    opts = opts or ReportOptions()
    data = load_score(score_path)
    ref = unroll(data.events, sections) if sections else data.events
    perf = load_midi(perf_path, annotate=False)
    perf = [e for e in perf if e.velocity >= opts.min_velocity]
    res = compare(ref, perf, timing_tol=opts.timing_tol, free_final_timing=opts.free_final_timing)
    renderer = ScoreRenderer(score_path, options={"pageWidth": 2200, "scale": 38})
    link = renderer.link(data.events)
    d = build_data(ref, perf, res, link, opts, sections)
    d["score_bpm"] = bpm or (data.tempo_map.segments[0][1] if data.tempo_map.segments else 120)
    d["audio"] = os.path.relpath(audio, out.parent).replace("\\", "/") if audio else None
    svg = "".join(renderer.svg_pages())
    title = title or f"연주 분석: {Path(perf_path).stem}"
    page = TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__SVG__", svg).replace(
        "__DATA__", json.dumps(d, ensure_ascii=False).replace("</", "<\\/"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


TEMPLATE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --bg:#f4f3f0; --surface:#fcfcfb; --line:#e4e3df; --grid:#ecebe7;
  --ink:#0b0b0b; --ink2:#52514e; --ink3:#7d7c77;
  --c-pitch:#2a78d6; --c-note:#eb6834; --c-timing:#1baf7a; --ref:#9a9993; --ok:#b9b8b2;
  --sel:#0b0b0b;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg:#111110; --surface:#1a1a19; --line:#34332f; --grid:#2a2a27;
    --ink:#f0efec; --ink2:#c3c2b7; --ink3:#929189;
    --c-pitch:#3987e5; --c-note:#d95926; --c-timing:#199e70; --ref:#7d7c77; --ok:#55544f; --sel:#f0efec;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg:#111110; --surface:#1a1a19; --line:#34332f; --grid:#2a2a27;
  --ink:#f0efec; --ink2:#c3c2b7; --ink3:#929189;
  --c-pitch:#3987e5; --c-note:#d95926; --c-timing:#199e70; --ref:#7d7c77; --ok:#55544f; --sel:#f0efec;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif; }
main { max-width:1180px; margin:0 auto; padding:20px 16px 48px; }
h1 { font-size:1.4rem; margin:0 0 4px; } h2 { font-size:1.02rem; margin:0 0 10px; }
.sub { color:var(--ink2); margin:0 0 16px; font-size:.92rem; }
.card { background:var(--surface); border:1px solid var(--line); border-radius:12px; padding:16px; margin:14px 0; min-width:0; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }
.tile { background:var(--surface); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }
.tile span { color:var(--ink2); font-size:.85rem; } .tile b { display:block; font-size:1.6rem; font-weight:700; letter-spacing:-.01em; }
.tile small { color:var(--ink3); font-size:.8rem; }
.controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:16px 0 0; }
.controls label { color:var(--ink2); font-size:.85rem; margin-right:2px; }
select, button.chip { font:inherit; font-size:.88rem; color:var(--ink); background:var(--surface); border:1px solid var(--line);
  border-radius:999px; padding:4px 12px; cursor:pointer; }
button.chip[aria-pressed="false"] { opacity:.45; }
.sw { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:0; }
.grid2 { display:grid; grid-template-columns:minmax(0,1.25fr) minmax(0,1fr); gap:14px; }
@media (max-width:900px) { .grid2 { grid-template-columns:minmax(0,1fr); } }
.score { background:#fff; border-radius:8px; padding:4px; overflow-x:auto; }
.score svg { width:100%; height:auto; display:block; }
.score g.note.flag { cursor:pointer; }
.score g.note.flag.g-pitch, .score g.note.flag.g-pitch * { fill:#2a78d6; stroke:#2a78d6; }
.score g.note.flag.g-note, .score g.note.flag.g-note * { fill:#eb6834; stroke:#eb6834; }
.score g.note.flag.g-timing, .score g.note.flag.g-timing * { fill:#1baf7a; stroke:#1baf7a; }
.score g.note.flag.missing { opacity:.55; }
.score .selmark { fill:#eda100; fill-opacity:.35; stroke:#c98500; stroke-width:12; pointer-events:none; }
.list { max-height:440px; overflow:auto; }
table { width:100%; border-collapse:collapse; font-size:.88rem; }
th { text-align:left; color:var(--ink2); font-weight:600; position:sticky; top:0; background:var(--surface); }
th, td { padding:6px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }
td.desc { white-space:normal; }
tr.row { cursor:pointer; } tr.row:hover { background:var(--grid); } tr.row.sel { background:var(--grid); box-shadow:inset 3px 0 0 var(--sel); }
.tag { display:inline-flex; align-items:center; font-size:.8rem; color:var(--ink); }
.unc { display:inline-block; margin-left:6px; font-size:.75rem; color:var(--ink); border:1px dashed var(--ink3); border-radius:6px; padding:0 5px; }
.muted { color:var(--ink2); font-size:.85rem; }
.detail { min-height:44px; margin:8px 0 0; color:var(--ink2); font-size:.9rem; }
.detail b { color:var(--ink); }
.chart { position:relative; width:100%; }
.chart svg { display:block; width:100%; height:auto; overflow:visible; }
.axis text { fill:var(--ink2); font-size:11px; } .axis line, .axis path { stroke:var(--line); }
.tip { position:absolute; pointer-events:none; background:var(--surface); color:var(--ink); border:1px solid var(--line);
  border-radius:8px; padding:6px 9px; font-size:.8rem; box-shadow:0 4px 14px rgba(0,0,0,.12); white-space:nowrap; display:none; z-index:5; }
.legend { display:flex; flex-wrap:wrap; gap:14px; font-size:.82rem; color:var(--ink2); margin:0 0 8px; }
.legend i { display:inline-block; width:16px; height:9px; border-radius:2px; margin-right:6px; vertical-align:0; }
audio { width:100%; margin-top:8px; }
details summary { cursor:pointer; color:var(--ink2); font-size:.85rem; }
.empty { color:var(--ink2); padding:12px 0; }
</style></head>
<body><main>
<h1>__TITLE__</h1>
<p class="sub" id="sub"></p>
<section class="tiles" id="tiles"></section>

<div class="controls">
  <label for="pass">회차</label><select id="pass"></select>
  <span style="width:8px"></span>
  <button class="chip" data-g="pitch" aria-pressed="true"><span class="sw" style="background:var(--c-pitch)"></span>음정</button>
  <button class="chip" data-g="note" aria-pressed="true"><span class="sw" style="background:var(--c-note)"></span>빠뜨림 · 추가음</button>
  <button class="chip" data-g="timing" aria-pressed="true"><span class="sw" style="background:var(--c-timing)"></span>빠름 · 늦음</button>
  <button class="chip" id="unc-only" aria-pressed="false">확인 필요만</button>
</div>

<div class="grid2">
  <section class="card"><h2>악보</h2>
    <p class="muted">색칠된 음표를 누르면 자세한 내용과 그 부분의 피아노롤이 보입니다. 빠뜨린 음은 흐리게, 추가음은 가장 가까운 악보 음에 표시됩니다.</p>
    <div class="score" id="score">__SVG__</div>
  </section>
  <section class="card"><h2>지적된 곳 <span class="muted" id="count"></span></h2>
    <div class="detail" id="detail">목록이나 악보에서 지적된 음을 선택하세요.</div>
    <div id="audio-wrap"></div>
    <div class="list"><table><thead><tr><th>유형</th><th>마디</th><th>회차</th><th>내용</th></tr></thead><tbody id="rows"></tbody></table></div>
  </section>
</div>

<section class="card"><h2>피아노롤: 악보 음 vs 실제 친 음</h2>
  <div class="legend"><span><i style="border:1.5px solid var(--ref);background:transparent"></i>악보 음 (연주 템포에 맞춰 배치)</span>
    <span><i style="background:var(--ok)"></i>맞게 친 음</span>
    <span><i style="background:var(--c-pitch)"></i>음정</span><span><i style="background:var(--c-note)"></i>추가음 / 빠뜨린 자리</span>
    <span><i style="background:var(--c-timing)"></i>빠름 · 늦음</span></div>
  <div class="chart" id="roll"></div>
  <p class="muted" id="roll-cap"></p>
</section>

<div class="grid2">
  <section class="card"><h2>마디별 지적 수</h2><div class="chart" id="bars"></div>
    <details><summary>표로 보기</summary><div class="list" style="max-height:260px"><table id="mtable"></table></div></details></section>
  <section class="card"><h2>연주 템포 흐름</h2><div class="chart" id="tempo"></div>
    <p class="muted">점선 = 악보 템포. 세로선 = 회차 시작.</p></section>
</div>
</main>
<div class="tip" id="tip"></div>
<script>
const D = __DATA__;
{ const m = location.hash.match(/theme=(light|dark)/); if (m) document.documentElement.dataset.theme = m[1]; }
const $ = s => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const GROUP_VAR = {pitch:"--c-pitch", note:"--c-note", timing:"--c-timing"};
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const state = { pass: "all", groups: new Set(["pitch","note","timing"]), uncOnly: false, sel: null };
const fmt = (n, d=0) => Number(n).toLocaleString("ko-KR", {maximumFractionDigits:d, minimumFractionDigits:d});
const median = a => { const s=[...a].sort((x,y)=>x-y); return s.length ? s[Math.floor(s.length/2)] : NaN; };
const bpmAt = D.slope.map(s => D.score_bpm / Math.max(s, 1e-3));

// ---------- 요약 ----------
const nUnc = D.items.filter(x => x.uncertain).length;
const dur = Math.max(...D.perf.map(p => p.t1)) - Math.min(...D.perf.map(p => p.t0));
$("#sub").textContent = `${D.passes.length > 1 ? D.passes.length + "회차 (도돌이표 포함) · " : ""}연주 길이 ${fmt(dur)}초 · 기준 음 ${fmt(D.n_ref)}개 · 전사된 음 ${fmt(D.n_perf)}개`;
const tiles = [
  ["맞게 친 음", `${fmt(100 * D.n_correct / D.n_ref, 1)}%`, `${fmt(D.n_correct)} / ${fmt(D.n_ref)}`],
  ["지적된 곳", fmt(D.items.length), "악보와 다르게 친 곳"],
  ["확인 필요", fmt(nUnc), "전사 오류일 수 있는 지적"],
  ["중앙 템포", `♩=${fmt(median(bpmAt))}`, `악보 ♩=${fmt(D.score_bpm)}`],
];
$("#tiles").innerHTML = tiles.map(([a,b,c]) => `<div class="tile"><span>${a}</span><b>${b}</b><small>${c}</small></div>`).join("");

// ---------- 회차 선택 ----------
const passSel = $("#pass");
passSel.innerHTML = `<option value="all">전체</option>` + D.passes.map((p,i) => `<option value="${i}">${p.label}</option>`).join("");
if (D.passes.length < 2) passSel.disabled = true;
passSel.onchange = () => { state.pass = passSel.value; refresh(); };
document.querySelectorAll("button.chip[data-g]").forEach(b => b.onclick = () => {
  const g = b.dataset.g; state.groups.has(g) ? state.groups.delete(g) : state.groups.add(g);
  b.setAttribute("aria-pressed", state.groups.has(g)); refresh();
});
$("#unc-only").onclick = e => { state.uncOnly = !state.uncOnly; e.currentTarget.setAttribute("aria-pressed", state.uncOnly); refresh(); };
const visible = () => D.items.filter(x => (state.pass === "all" || x.pass == state.pass) && state.groups.has(x.group)
                                          && (!state.uncOnly || x.uncertain));

// ---------- 녹음 ----------
let audio = null;
if (D.audio) {
  $("#audio-wrap").innerHTML = `<audio id="audio" controls preload="metadata" src="${D.audio}"></audio>`;
  audio = $("#audio");
  audio.addEventListener("error", () => { $("#audio-wrap").innerHTML = `<p class="muted">녹음 파일을 찾을 수 없음: ${D.audio}</p>`; audio = null; });
  audio.addEventListener("timeupdate", () => { if (!audio.paused) drawRoll(audio.currentTime, true); });
}

// ---------- 목록 / 악보 ----------
function describe(x) {
  const hand = x.hand ? x.hand + " " : "";
  if (x.kind === "pitch") return `${hand}${x.expect}(${x.expect_ko}) 대신 <b>${x.played}(${x.played_ko})</b>`;
  if (x.kind === "missing") return `${hand}${x.expect}(${x.expect_ko}) <b>빠뜨림</b>`;
  if (x.kind === "extra") return `악보에 없는 <b>${x.played}(${x.played_ko})</b>`;
  return `${hand}${x.expect}(${x.expect_ko}) <b>${Math.abs(x.dev)}ms ${x.kind === "early" ? "빠름" : "늦음"}</b>`;
}
function tagHtml(x) {
  return `<span class="tag"><span class="sw" style="background:var(${GROUP_VAR[x.group]})"></span>${x.ko}</span>`;
}
const noteEl = vid => vid ? document.getElementById(vid) : null;
function refresh() {
  document.querySelectorAll("#score g.note.flag").forEach(el => el.classList.remove("flag","g-pitch","g-note","g-timing","missing"));
  const vis = visible();
  for (const x of vis) {
    const el = noteEl(x.vid); if (!el) continue;
    el.classList.add("flag", "g-" + x.group); if (x.kind === "missing") el.classList.add("missing");
  }
  $("#count").textContent = `(${vis.length}${vis.length !== D.items.length ? " / " + D.items.length : ""})`;
  $("#rows").innerHTML = vis.length ? vis.map(x => {
    const i = D.items.indexOf(x);
    return `<tr class="row${state.sel === i ? " sel" : ""}" data-i="${i}"><td>${tagHtml(x)}</td><td>${x.m}</td>
      <td>${D.passes.length > 1 ? x.pass + 1 : "-"}</td><td class="desc">${describe(x)}${x.uncertain ? '<span class="unc">확인 필요</span>' : ""}</td></tr>`;
  }).join("") : `<tr><td colspan="4" class="empty">조건에 맞는 지적이 없습니다.</td></tr>`;
  document.querySelectorAll("tr.row").forEach(r => r.onclick = () => select(+r.dataset.i, true));
  drawBars();
}
function select(i, fromList) {
  state.sel = i; const x = D.items[i];
  document.querySelectorAll("#score g.note.sel").forEach(el => el.classList.remove("sel"));
  const el = noteEl(x.vid);
  document.querySelectorAll("#score .selmark").forEach(n => n.remove());
  if (el) {
    el.classList.add("sel");
    const b = el.getBBox(), pad = Math.max(b.width, b.height) * 0.6;
    const ring = document.createElementNS(NS, "ellipse");
    Object.entries({cx:b.x + b.width/2, cy:b.y + b.height/2, rx:b.width/2 + pad, ry:b.height/2 + pad, class:"selmark"})
      .forEach(([k,v]) => ring.setAttribute(k, v));
    el.parentNode.insertBefore(ring, el);
    if (fromList) el.scrollIntoView({block:"nearest", inline:"center", behavior:"smooth"});
  }
  document.querySelectorAll("tr.row").forEach(r => r.classList.toggle("sel", +r.dataset.i === i));
  const row = document.querySelector(`tr.row[data-i="${i}"]`); if (row && !fromList) row.scrollIntoView({block:"nearest"});
  $("#detail").innerHTML = `${tagHtml(x)} &nbsp;<b>${x.m}마디${x.beat ? " " + x.beat + "박" : ""}</b>${D.passes.length > 1 ? " · " + (x.pass + 1) + "회차" : ""} · 녹음 ${fmt(x.t, 1)}초<br>${describe(x)}`
    + (x.uncertain ? `<br><span class="unc">확인 필요</span> ${x.uncertain}` : "");
  drawRoll(x.t, false);
  if (audio) { audio.currentTime = Math.max(0, x.t - 1.5); audio.play().catch(() => {}); }
}
document.querySelector("#score").addEventListener("click", e => {
  const g = e.target.closest("g.note.flag"); if (!g) return;
  const vis = visible(); const cand = vis.filter(x => x.vid === g.id);
  if (!cand.length) return;
  const cur = cand.findIndex(x => D.items.indexOf(x) === state.sel);       // 같은 음표의 여러 회차는 눌러서 순환
  select(D.items.indexOf(cand[(cur + 1) % cand.length]), false);
});

// ---------- 공통 SVG ----------
function el(tag, attrs, parent) { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (parent) parent.appendChild(n); return n; }
const tip = $("#tip");
function showTip(evt, html, host) {
  tip.innerHTML = html; tip.style.display = "block";
  const pad = 12, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY - h - pad;
  if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
  if (y < 8) y = evt.clientY + pad;
  tip.style.left = (x + window.scrollX) + "px"; tip.style.top = (y + window.scrollY) + "px";
}
const hideTip = () => tip.style.display = "none";
function niceTicks(lo, hi, n) { const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1,2,5,10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6)); return out; }

// ---------- 피아노롤 ----------
const PNAME = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"];
let rollCenter = D.perf.length ? D.perf[0].t0 + 3 : 0;
function drawRoll(center, follow) {
  rollCenter = center;
  const host = $("#roll"), W = host.clientWidth || 900, H = 300, L = 44, R = 10, T = 8, B = 26, span = 7;
  const t0 = follow ? center - span * 0.3 : center - span / 2, t1 = t0 + span;
  const refs = D.ref.filter(n => n.t1 > t0 && n.t0 < t1), perfs = D.perf.filter(n => n.t1 > t0 && n.t0 < t1);
  const ps = [...refs, ...perfs].map(n => n.p); if (!ps.length) { host.innerHTML = '<p class="empty">이 구간에 음이 없습니다.</p>'; return; }
  const pLo = Math.min(...ps) - 2, pHi = Math.max(...ps) + 2, rowH = (H - T - B) / (pHi - pLo + 1);
  const X = t => L + (t - t0) / (t1 - t0) * (W - L - R), Y = p => T + (pHi - p) * rowH;
  const svg = el("svg", {viewBox:`0 0 ${W} ${H}`, role:"img", "aria-label":"피아노롤"});
  const ax = el("g", {class:"axis"}, svg);
  for (let p = pLo; p <= pHi; p++) if (p % 12 === 0) {
    el("line", {x1:L, x2:W-R, y1:Y(p)+rowH, y2:Y(p)+rowH, stroke:css("--grid")}, ax);
    el("text", {x:L-6, y:Y(p)+rowH-2, "text-anchor":"end"}, ax).textContent = "C" + (p/12-1);
  }
  for (const t of niceTicks(t0, t1, 7)) { if (t < t0) continue;
    el("line", {x1:X(t), x2:X(t), y1:T, y2:H-B, stroke:css("--grid")}, ax);
    el("text", {x:X(t), y:H-B+16, "text-anchor":"middle"}, ax).textContent = fmt(t, 0) + "초"; }
  const sel = state.sel != null ? D.items[state.sel] : null;
  const cp = el("clipPath", {id:"rollclip"}, el("defs", {}, svg));
  el("rect", {x:L, y:0, width:W-L-R, height:H}, cp);
  const plot = el("g", {"clip-path":"url(#rollclip)"}, svg);
  const KCOL = {correct:"--ok", pitch:"--c-pitch", extra:"--c-note", early:"--c-timing", late:"--c-timing"};
  for (const n of perfs) {
    const r = el("rect", {x:X(n.t0), y:Y(n.p)+rowH*0.25, width:Math.max(3, X(n.t1)-X(n.t0)), height:Math.max(2, rowH*0.5), rx:2,
      fill:css(KCOL[n.k] || "--ok"), stroke:css("--surface"), "stroke-width":1}, plot);
    const txt = `친 음 <b>${PNAME[n.p%12]}${Math.floor(n.p/12)-1}</b> · ${fmt(n.t0,2)}초 · 세기 ${n.v}<br>${n.k === "correct" ? "맞음" : ({pitch:"음정 오류",extra:"추가음",early:"빠름",late:"늦음"})[n.k]}`;
    r.addEventListener("mousemove", e => showTip(e, txt)); r.addEventListener("mouseleave", hideTip);
  }
  const missing = new Set(D.items.filter(x => x.kind === "missing").map(x => x.ref));
  for (const n of refs) {
    const r = el("rect", {x:X(n.t0), y:Y(n.p)+0.5, width:Math.max(3, X(n.t1)-X(n.t0)), height:Math.max(2, rowH-1), rx:3,
      fill: missing.has(n.id) ? css("--c-note") : "none", "fill-opacity": missing.has(n.id) ? .25 : 0,
      stroke: missing.has(n.id) ? css("--c-note") : css("--ref"), "stroke-width":1.5,
      "stroke-dasharray": missing.has(n.id) ? "4 2" : "none"}, plot);
    const txt = `악보 음 <b>${PNAME[n.p%12]}${Math.floor(n.p/12)-1}</b> · ${n.m}마디${missing.has(n.id) ? "<br>빠뜨림" : ""}`;
    r.addEventListener("mousemove", e => showTip(e, txt)); r.addEventListener("mouseleave", hideTip);
  }
  if (sel && !follow) el("line", {x1:X(sel.t), x2:X(sel.t), y1:T, y2:H-B, stroke:css("--sel"), "stroke-width":1.5, "stroke-dasharray":"3 3"}, svg);
  if (follow) el("line", {x1:X(center), x2:X(center), y1:T, y2:H-B, stroke:css("--sel"), "stroke-width":2}, svg);
  host.replaceChildren(svg);
  $("#roll-cap").textContent = `${fmt(t0,1)}~${fmt(t1,1)}초 구간 (녹음 시간축). 테두리만 있는 칸 = 악보 음, 채워진 칸 = 실제로 친 음.`;
}

// ---------- 마디별 지적 수 ----------
function drawBars() {
  const host = $("#bars"), W = host.clientWidth || 500, H = 220, L = 34, R = 8, T = 10, B = 28;
  const vis = visible(), ms = D.measures, cnt = Object.fromEntries(ms.map(m => [m, []]));
  for (const x of vis) if (cnt[x.m]) cnt[x.m].push(x);
  const maxC = Math.max(1, ...ms.map(m => cnt[m].length));
  const bw = (W - L - R) / ms.length, Yv = v => T + (1 - v / maxC) * (H - T - B);
  const svg = el("svg", {viewBox:`0 0 ${W} ${H}`, role:"img", "aria-label":"마디별 지적 수"});
  const ax = el("g", {class:"axis"}, svg);
  for (const v of niceTicks(0, maxC, 4).filter(v => Number.isInteger(v))) {
    el("line", {x1:L, x2:W-R, y1:Yv(v), y2:Yv(v), stroke:css("--grid")}, ax);
    el("text", {x:L-6, y:Yv(v)+4, "text-anchor":"end"}, ax).textContent = v; }
  const every = Math.ceil(ms.length / 12);
  ms.forEach((m, i) => {
    if (i % every === 0) el("text", {x:L + bw*(i+.5), y:H-B+16, "text-anchor":"middle"}, ax).textContent = m;
    const c = cnt[m].length, x = L + bw*i + 1, w = Math.max(1, bw - 2);
    if (c) {
      const h = H - B - Yv(c), y = Yv(c);
      el("path", {d:`M${x},${H-B} V${y+Math.min(4,h)} Q${x},${y} ${x+Math.min(4,w/2)},${y} H${x+w-Math.min(4,w/2)} Q${x+w},${y} ${x+w},${y+Math.min(4,h)} V${H-B} Z`,
                  fill:css("--c-pitch")}, svg);
    }
    const hit = el("rect", {x:L + bw*i, y:T, width:bw, height:H-T-B, fill:"transparent"}, svg);
    const kinds = {}; cnt[m].forEach(x => kinds[x.ko] = (kinds[x.ko] || 0) + 1);
    const txt = `<b>${m}마디</b> · 지적 ${c}개` + (c ? "<br>" + Object.entries(kinds).map(([k,v]) => `${k} ${v}`).join(" · ") : "");
    hit.addEventListener("mousemove", e => showTip(e, txt)); hit.addEventListener("mouseleave", hideTip);
    hit.style.cursor = c ? "pointer" : "default";
    hit.onclick = () => { if (c) select(D.items.indexOf(cnt[m][0]), true); };
  });
  el("line", {x1:L, x2:W-R, y1:H-B, y2:H-B, stroke:css("--line")}, ax);
  host.replaceChildren(svg);
  $("#mtable").innerHTML = `<tr><th>마디</th><th>지적</th><th>내용</th></tr>` + ms.filter(m => cnt[m].length).map(m =>
    `<tr><td>${m}</td><td>${cnt[m].length}</td><td>${cnt[m].map(x => x.ko).join(", ")}</td></tr>`).join("")
    || `<tr><td colspan="3" class="empty">지적 없음</td></tr>`;
}

// ---------- 템포 흐름 ----------
function drawTempo() {
  const host = $("#tempo"), W = host.clientWidth || 500, H = 220, L = 40, R = 10, T = 14, B = 28;
  const xs = D.tq, ys = bpmAt, x0 = xs[0], x1 = xs[xs.length-1];
  const lo = Math.min(...ys, D.score_bpm) - 6, hi = Math.max(...ys, D.score_bpm) + 6;
  const X = t => L + (t - x0) / (x1 - x0) * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  const svg = el("svg", {viewBox:`0 0 ${W} ${H}`, role:"img", "aria-label":"연주 템포 흐름"});
  const ax = el("g", {class:"axis"}, svg);
  for (const v of niceTicks(lo, hi, 4)) { el("line", {x1:L, x2:W-R, y1:Y(v), y2:Y(v), stroke:css("--grid")}, ax);
    el("text", {x:L-6, y:Y(v)+4, "text-anchor":"end"}, ax).textContent = v; }
  for (const t of niceTicks(x0, x1, 6)) el("text", {x:X(t), y:H-B+16, "text-anchor":"middle"}, ax).textContent = fmt(t) + "초";
  D.passes.slice(1).forEach(p => el("line", {x1:X(p.t0), x2:X(p.t0), y1:T, y2:H-B, stroke:css("--line"), "stroke-width":1.5}, ax));
  el("line", {x1:L, x2:W-R, y1:Y(D.score_bpm), y2:Y(D.score_bpm), stroke:css("--ink3"), "stroke-dasharray":"4 4"}, ax);
  el("path", {d: xs.map((t,i) => (i ? "L" : "M") + X(t).toFixed(1) + "," + Y(ys[i]).toFixed(1)).join(""), fill:"none",
              stroke:css("--c-pitch"), "stroke-width":2, "stroke-linejoin":"round"}, svg);
  const cross = el("line", {y1:T, y2:H-B, stroke:css("--ink3"), visibility:"hidden"}, svg);
  const dot = el("circle", {r:4, fill:css("--c-pitch"), stroke:css("--surface"), "stroke-width":2, visibility:"hidden"}, svg);
  const hit = el("rect", {x:L, y:T, width:W-L-R, height:H-T-B, fill:"transparent"}, svg);
  hit.addEventListener("mousemove", e => {
    const box = svg.getBoundingClientRect(), t = x0 + ((e.clientX - box.left) * W / box.width - L) / (W - L - R) * (x1 - x0);
    let i = 0; while (i < xs.length - 1 && xs[i] < t) i++;
    cross.setAttribute("x1", X(xs[i])); cross.setAttribute("x2", X(xs[i])); cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", X(xs[i])); dot.setAttribute("cy", Y(ys[i])); dot.setAttribute("visibility", "visible");
    showTip(e, `${fmt(xs[i],1)}초 · ♩=<b>${fmt(ys[i])}</b>`);
  });
  hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility","hidden"); dot.setAttribute("visibility","hidden"); });
  hit.onclick = e => { const box = svg.getBoundingClientRect(); const t = x0 + ((e.clientX - box.left) * W / box.width - L) / (W - L - R) * (x1 - x0);
    drawRoll(t, false); if (audio) { audio.currentTime = Math.max(0, t - 1); } };
  host.replaceChildren(svg);
}

refresh(); drawRoll(rollCenter, false); drawTempo();
{ const m = location.hash.match(/sel=(\d+)/); if (m && D.items[+m[1]]) select(+m[1], true); }   // 예: report.html#sel=0
let rz; window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { drawRoll(rollCenter, false); drawBars(); drawTempo(); }, 150); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawRoll(rollCenter, false); drawBars(); drawTempo(); });
</script>
</body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description="악보 + 연주 MIDI -> 피드백 보고서 HTML")
    ap.add_argument("score", type=Path)
    ap.add_argument("perf", type=Path, help="연주 MIDI (녹음 전사 결과 등)")
    ap.add_argument("--sections", type=int, nargs="+", metavar="M", help="도돌이표 펼치기 (예: 1 15 1 15 16 38 16 38)")
    ap.add_argument("--audio", type=Path, help="원본 녹음 파일 (지적한 곳을 눌러 바로 들어 볼 수 있음)")
    ap.add_argument("--title")
    ap.add_argument("--out", type=Path, default=Path("report.html"))
    args = ap.parse_args(argv)
    sections = None
    if args.sections:
        if len(args.sections) % 2:
            ap.error("--sections 는 (시작, 끝) 쌍으로")
        sections = list(zip(args.sections[::2], args.sections[1::2]))
    out = render(args.score, args.perf, sections, args.audio, args.title, args.out)
    print("saved", out)


if __name__ == "__main__":
    main()
