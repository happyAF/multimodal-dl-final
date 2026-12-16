"""발표·보고서용 피드백 화면(HTML) 생성.

- reports/take01.html        : 실제 녹음 take01 (녹음 파일이 있으면 지적한 곳 바로 재생)
- reports/take01_demo.html   : take01 전사에 오류 10% 를 넣은 예시 (모든 오류 유형이 보이는 데모)

실행: uv run python experiments/make_reports.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compare import compare  # noqa: E402
from src.events import load_midi, save_midi  # noqa: E402
from src.report import render  # noqa: E402
from src.score import load_score, unroll  # noqa: E402
from src.synth import SynthConfig, inject_errors  # noqa: E402

SCORE = ROOT / "data/scores/clementi-sonatina-op36no1-1st.mxl"
REC = ROOT / "data/recordings"
OUT = ROOT / "reports"
TITLE = "클레멘티 소나티네 Op.36 No.1 1악장"


def main():
    meta = json.loads((REC / "takes.json").read_text(encoding="utf-8"))["take01"]
    sections = [tuple(s) for s in meta["sections"]]
    perf_mid = REC / "transcribed/take01.mid"
    audio = REC / "audio/take01.m4a"
    print("saved", render(SCORE, perf_mid, sections, audio if audio.exists() else None,
                          f"{TITLE} · take01 (실제 녹음)", OUT / "take01.html"))

    # 데모: 실제 연주에 오류 10% 주입 (seed 고정)
    ref = unroll(load_score(SCORE).events, sections)
    perf = [e for e in load_midi(perf_mid, annotate=False) if e.velocity >= 10]
    base = compare(ref, perf, free_final_timing=True)
    last = max(e.onset for e in ref)
    matched = {x.ref.id: x.perf for x in base.results if x.kind == "correct" and abs(x.ref.onset - last) > 1e-6}
    new, labels = inject_errors(ref, perf, matched, base.time_map, SynthConfig(error_rate=0.1),
                                np.random.default_rng(7))
    demo_mid = OUT / "take01_demo.mid"
    save_midi(new, demo_mid)
    print("saved", render(SCORE, demo_mid, sections, None,
                          f"{TITLE} · 데모 (실제 연주에 오류 {len(labels)}개를 넣은 예시)", OUT / "take01_demo.html"))
    kinds = {}
    for l in labels:
        kinds[l.kind] = kinds.get(l.kind, 0) + 1
    print("injected:", kinds)


if __name__ == "__main__":
    main()
