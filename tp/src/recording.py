"""실제 녹음 실험 (실험 3) 계획: 클레멘티 소나티네 Op.36 No.1 1악장 1~8마디.

연주(take)마다 일부러 틀릴 곳을 미리 정해 두고, 그 목록을 정답 라벨로 쓴다.
- pitch   : 정해진 음 대신 다른 음을 친다         (ref_id, 실제로 칠 음높이)
- missing : 정해진 음을 치지 않는다               (ref_id)
- extra   : 정해진 음을 칠 때 옆 건반을 같이 누른다 (함께 칠 ref_id, 추가로 누를 음높이)

실행: uv run python -m src.recording   -> data/recordings/plan.json, data/recordings/guide.html
"""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.score import ScoreRenderer, load_score

SCORE = Path("data/scores/clementi-sonatina-op36no1-1st.mxl")
MEASURES = (1, 8)
OUT = Path("data/recordings")

KO = {0: "도", 1: "도#", 2: "레", 3: "레#", 4: "미", 5: "파", 6: "파#", 7: "솔", 8: "솔#", 9: "라", 10: "라#", 11: "시"}
LETTER = {0: "C", 1: "C#", 2: "D", 3: "D#", 4: "E", 5: "F", 6: "F#", 7: "G", 8: "G#", 9: "A", 10: "A#", 11: "B"}
COLOR = {"pitch": "#d03b3b", "missing": "#8a5cd6", "extra": "#1baf7a"}


def note_name(p: int) -> str:
    return f"{LETTER[p % 12]}{p // 12 - 1}({KO[p % 12]})"


@dataclass
class PlannedError:
    kind: str                    # pitch / missing / extra
    ref_id: str                  # pitch·missing: 대상 음표, extra: 함께 칠 음표
    play: int | None = None      # pitch: 대신 칠 음, extra: 추가로 누를 음
    measure: int | None = None
    text: str = ""


@dataclass
class Take:
    name: str
    title: str
    errors: list[PlannedError] = field(default_factory=list)


def _plan() -> list[Take]:
    E = PlannedError
    return [
        Take("take01", "정확하게 연주 (1)"),
        Take("take02", "정확하게 연주 (2)"),
        Take("take03", "음정 틀리기 3곳", [E("pitch", "r4", 69), E("pitch", "r23", 76), E("pitch", "r40", 77)]),
        Take("take04", "음 빠뜨리기 3곳", [E("missing", "r11"), E("missing", "r32"), E("missing", "r42")]),
        Take("take05", "옆 건반 같이 누르기 3곳", [E("extra", "r10", 69), E("extra", "r38", 64), E("extra", "r58", 50)]),
        Take("take06", "섞어서 3곳", [E("pitch", "r15", 76), E("missing", "r46"), E("extra", "r33", 74)]),
    ]


def _position(ev, e) -> str:
    """'3마디 오른손 2번째 음' 같은 설명 (같은 마디·같은 손에서의 순서)."""
    hand = "오른손" if e.track == 0 else "왼손"
    same = sorted({x.onset for x in ev if x.measure == e.measure and x.track == e.track})
    k = same.index(e.onset) + 1
    return f"{e.measure}마디 {hand} {k}번째 음"


def build_plan():
    data = load_score(SCORE, measures=MEASURES)
    ev = {e.id: e for e in data.events}
    takes = _plan()
    for t in takes:
        for x in t.errors:
            e = ev[x.ref_id]
            x.measure = e.measure
            pos = _position(data.events, e)
            if x.kind == "pitch":
                x.text = f"{pos}: {note_name(e.pitch)} 대신 <b>{note_name(x.play)}</b> 치기"
            elif x.kind == "missing":
                x.text = f"{pos}: {note_name(e.pitch)} <b>치지 않기</b>"
            else:
                x.text = f"{pos}: {note_name(e.pitch)} 칠 때 <b>{note_name(x.play)}</b> 같이 누르기"
    return data, takes


def save_plan(takes, path: Path = OUT / "plan.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {"score": str(SCORE), "measures": list(MEASURES),
           "takes": [{"name": t.name, "title": t.title, "errors": [asdict(x) for x in t.errors]} for t in takes]}
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_plan(path: Path = OUT / "plan.json") -> list[Take]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return [Take(t["name"], t["title"], [PlannedError(**x) for x in t["errors"]]) for t in obj["takes"]]


GUIDE_CSS = """
:root { --bg:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; --card:#ffffff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#16161a; --ink:#f2f2f0; --ink2:#b5b4ae; --line:#34343a; --card:#1f1f24; } }
body { background:var(--bg); color:var(--ink); font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif; margin:0; padding:16px; line-height:1.55; }
main { max-width:980px; margin:0 auto; }
h1 { font-size:1.4rem; } h2 { font-size:1.15rem; margin:0 0 .3rem; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin:18px 0; }
.score { background:#fff; border-radius:6px; padding:4px; overflow-x:auto; }
.score svg { width:100%; height:auto; }
.tag { display:inline-block; padding:0 .45em; border-radius:4px; color:#fff; font-size:.85em; margin-right:.3em; }
li { margin:.2rem 0; } .muted { color:var(--ink2); font-size:.92em; }
"""


def render_guide(data, takes, path: Path = OUT / "guide.html"):
    r = ScoreRenderer(SCORE, measures=MEASURES, options={"pageWidth": 2400, "scale": 45, "adjustPageHeight": True})
    link = r.link(data.events)
    kind_ko = {"pitch": "음정", "missing": "빠뜨림", "extra": "같이 누름"}
    cards = []
    for t in takes:
        # 같은 SVG 를 여러 번 넣으므로 id 가 겹침 -> 카드 id 로 범위를 한정한 CSS
        css = " ".join(f"#{t.name} g#{link[x.ref_id]}, #{t.name} g#{link[x.ref_id]} * "
                        f"{{ fill: {COLOR[x.kind]}; stroke: {COLOR[x.kind]}; }}"
                        for x in t.errors if x.ref_id in link)
        svg = f"<style>{css}</style>" + "".join(r.svg_pages())
        if t.errors:
            items = "".join(f'<li><span class="tag" style="background:{COLOR[x.kind]}">{kind_ko[x.kind]}</span>{x.text}</li>'
                            for x in t.errors)
            body = f"<ol>{items}</ol>"
        else:
            body = '<p class="muted">악보대로 정확하게 연주합니다. 실수하면 다시 녹음해 주세요.</p>'
        cards.append(f'<section class="card" id="{t.name}"><h2>{t.name}.m4a — {html.escape(t.title)}</h2>{body}'
                     f'<div class="score">{svg}</div></section>')
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>녹음 가이드</title>
<style>{GUIDE_CSS}</style></head><body><main>
<h1>녹음 가이드: 클레멘티 소나티네 Op.36 No.1, 1~8마디</h1>
<section class="card"><h2>공통 규칙</h2><ul>
<li>스마트폰을 피아노에서 약 1m 떨어진 곳에 두고, 조용한 방에서 녹음합니다.</li>
<li>연주 1개 = 파일 1개. 녹음 시작 후 1~2초 쉬고 연주를 시작합니다. 파일 이름은 각 카드 제목(take01 ...)으로 바꿔 주세요.</li>
<li>템포는 편하게, 일정하게 (악보 템포 ♩=156 보다 느려도 괜찮습니다). 페달은 쓰지 않습니다.</li>
<li>표시한 곳 말고 <b>다른 곳에서 실수하면 그 연주는 다시 녹음</b>해 주세요. 정답 라벨이 틀어집니다.</li>
<li>악보 색: <span class="tag" style="background:{COLOR['pitch']}">음정</span>다른 음 치기
<span class="tag" style="background:{COLOR['missing']}">빠뜨림</span>치지 않기
<span class="tag" style="background:{COLOR['extra']}">같이 누름</span>이 음을 칠 때 옆 건반도 같이</li>
</ul></section>
{''.join(cards)}
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def main():
    data, takes = build_plan()
    print("plan  ->", save_plan(takes))
    print("guide ->", render_guide(data, takes))
    for t in takes:
        print(t.name, t.title)
        for x in t.errors:
            print("   ", x.kind, x.ref_id, x.text.replace("<b>", "").replace("</b>", ""))


if __name__ == "__main__":
    main()
