"""Colab 전사용 입력 묶음 만들기.

흐름
1. (로컬)  uv run python -m src.colab_io pack
           -> data/colab/in/*.mid      : Colab 에 올릴 합성 연주 MIDI (오디오로 렌더링 후 전사됨)
           -> data/colab/labels/*.json : 정답 라벨 (로컬에만 두면 됨)
           -> data/colab/manifest.csv  : 케이스 목록 (곡, 구간, 오류 비율, 템포 배율 ...)
2. (VS Code) 로컬 data/colab/in 폴더를 Colab 파일 시스템 루트로 드래그 -> /content/in
3. (Colab) notebooks/colab_transcribe.ipynb 를 Colab GPU 커널로 실행 (렌더링 + Transkun 전사)
4. (VS Code) /content/out/transcribed 폴더를 로컬 data/colab/out/ 으로 드래그
5. (로컬)  실험 2 스크립트로 (A) 연주 MIDI vs (B) 전사 MIDI 비교
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from src import fixtures
from src.score import load_score
from src.synth import SynthConfig, make_case, prepare_reference, save_case

ROOT = Path("data/colab")
CLEMENTI = Path("data/scores/clementi-sonatina-op36no1-1st.mxl")


def references() -> dict[str, list]:
    """실험 2 에 쓸 기준 곡/구간 (이름 -> 기준 NoteEvent)."""
    refs = {}
    if CLEMENTI.exists():
        refs["clementi_m1-8"] = load_score(CLEMENTI, measures=(1, 8)).events
        refs["clementi_m16-23"] = load_score(CLEMENTI, measures=(16, 23)).events
    songs = fixtures.songs()
    refs["twinkle_twohand"] = prepare_reference(songs["twinkle_twohand"], fixtures.TEMPO)
    refs["ode_melody"] = prepare_reference(songs["ode_melody"], fixtures.TEMPO)
    return refs


def pack(n: int, rates: list[float], n_clean: int, seed: int, out: Path = ROOT) -> Path:
    rng = np.random.default_rng(seed)
    for sub in ("in", "labels"):
        d = out / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    rows = []
    for name, ref in references().items():
        # 연주 시작을 0 근처로 (구간 발췌는 원곡 시각이 수십 초부터 시작하므로)
        t0 = min(e.onset for e in ref)
        plan = [(0.0, k) for k in range(n_clean)] + [(r, k) for r in rates for k in range(n)]
        for rate, k in plan:
            cfg = SynthConfig(error_rate=rate, tempo_scale=(0.85, 1.25), offset=(0.5, 1.0))
            case = make_case(ref, cfg, rng)
            # 시작 시각 이동: perf 만 (ref 는 원곡 시각 유지, 정렬이 흡수)
            from dataclasses import replace
            case.perf = [replace(e, onset=e.onset - t0 * case.params["scale"]) for e in case.perf]
            cid = f"{name}__r{int(rate * 100):02d}__{k:02d}"
            save_case(case, out / "labels" / cid, tempo=fixtures.TEMPO)
            shutil.move(str((out / "labels" / cid).with_suffix(".mid")), out / "in" / f"{cid}.mid")
            rows.append({"case_id": cid, "ref": name, "rate": rate, "k": k,
                         "n_ref": len(ref), "n_perf": len(case.perf), "n_labels": len(case.labels),
                         "scale": round(case.params["scale"], 4),
                         "duration_s": round(max(e.offset for e in case.perf), 2)})

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total = sum(r["duration_s"] for r in rows)
    print(f"{len(rows)} cases -> {out / 'in'}  (총 오디오 길이 약 {total / 60:.1f}분)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Colab 전사용 입력 묶음 생성")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="합성 연주 MIDI + 정답 라벨 생성")
    p.add_argument("--n", type=int, default=8, help="오류 비율별 케이스 수")
    p.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.2])
    p.add_argument("--n-clean", type=int, default=3, help="오류 없는 케이스 수 (전사 자체 정확도 측정용)")
    p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "pack":
        pack(args.n, args.rates, args.n_clean, args.seed)


if __name__ == "__main__":
    main()
