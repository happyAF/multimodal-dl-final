"""합성 오류 연주 데이터 생성 (정답 라벨 포함).

정답 기준 음표열에 오류(음정/누락/추가/타이밍)를 무작위로 넣고, 미세 지터와 템포 변화를 적용해
"틀린 연주" MIDI와 정답 라벨을 만든다.

오류 주입은 **기준 시간축**에서 먼저 하고, 마지막에 템포 변화를 적용한다.
따라서 타이밍 오류의 실제 편차 = shift x (해당 지점의 국소 템포 배율).

실행 (데이터셋 저장):
  uv run python -m src.synth --rates 0.05 0.1 0.2 --n 20
  -> data/synthetic/<곡>/rate<r>/case<k>.mid + case<k>.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from src.events import NoteEvent, annotate_measures, assign_ids, events_to_pretty_midi, save_midi, sort_events

ERROR_TYPES = ("pitch", "missing", "extra", "timing")


@dataclass(frozen=True)
class Label:
    kind: str            # pitch / missing / extra / early / late
    ref_id: str | None
    perf_id: str | None
    measure: int | None
    detail: str = ""     # 예: "+2", "+0.213s"


@dataclass
class SynthConfig:
    error_rate: float = 0.1                    # 기준 음표 수 대비 오류 개수 비율
    error_types: Sequence[str] = ERROR_TYPES   # 균등 확률로 선택
    pitch_deltas: Sequence[int] = (-2, -1, 1, 2, -12, 12)
    pitch_delta_probs: Sequence[float] = (0.2, 0.25, 0.25, 0.2, 0.05, 0.05)
    shift_range: tuple[float, float] = (0.18, 0.35)  # 타이밍 오류 크기 [s, 기준 시간축]
    shift_gap_ratio: float = 0.4               # 이웃 onset 간격의 이 비율 이상 밀지 않음
    jitter_std: float = 0.012                  # 모든 음표 미세 흔들림 [s]
    jitter_clip: float = 0.025
    tempo_scale: tuple[float, float] = (1.0, 1.0)   # 전체 템포 배율 범위 (>1 이면 느리게)
    offset: tuple[float, float] = (0.0, 0.0)        # 시작 지연 [s]
    drift: tuple[float, float] = (0.0, 0.0)         # 점진적 템포 변화 계수 (끝에서 배율 1 + 2*drift)
    velocity_jitter: int = 10


@dataclass
class SynthCase:
    ref: list[NoteEvent]
    perf: list[NoteEvent]
    labels: list[Label]
    params: dict = field(default_factory=dict)


def prepare_reference(events: Sequence[NoteEvent], tempo: float, prefix: str = "r") -> list[NoteEvent]:
    """기준 곡 음표에 measure/beat 와 id 부여."""
    pm = events_to_pretty_midi(events, tempo=tempo)
    return assign_ids(annotate_measures(sort_events(events), pm), prefix=prefix)


def _measure_at(ref: Sequence[NoteEvent], t: float) -> int | None:
    m = None
    for e in ref:
        if e.onset <= t + 1e-6:
            m = e.measure
        else:
            break
    return m


def make_case(ref: Sequence[NoteEvent], cfg: SynthConfig, rng: np.random.Generator) -> SynthCase:
    ref = sort_events(ref)
    n = len(ref)
    n_err = max(1, int(round(cfg.error_rate * n))) if cfg.error_rate > 0 else 0
    onsets = np.array([e.onset for e in ref])
    group_onsets = np.unique(np.round(onsets, 3))
    t_end = float(max(e.offset for e in ref))

    # perf 작업 목록: (event, label_kind, ref_id, detail)
    work: dict[str, list] = {e.id: [e, "correct", e.id, ""] for e in ref}
    extras: list[tuple[NoteEvent, str]] = []
    used: set[str] = set()

    types = list(rng.choice(cfg.error_types, size=n_err))
    for etype in types:
        candidates = [e for e in ref if e.id not in used]
        if etype != "extra" and not candidates:
            break
        if etype == "pitch":
            for _ in range(20):
                e = candidates[rng.integers(len(candidates))]
                delta = int(rng.choice(cfg.pitch_deltas, p=cfg.pitch_delta_probs))
                new_pitch = e.pitch + delta
                same_time = {r.pitch for r in ref if abs(r.onset - e.onset) < 0.05}
                if 21 <= new_pitch <= 108 and new_pitch not in same_time:
                    work[e.id] = [replace(e, pitch=new_pitch), "pitch", e.id, f"{delta:+d}"]
                    used.add(e.id)
                    break
        elif etype == "missing":
            e = candidates[rng.integers(len(candidates))]
            work[e.id] = [None, "missing", e.id, ""]
            used.add(e.id)
        elif etype == "timing":
            for _ in range(20):
                e = candidates[rng.integers(len(candidates))]
                sign = 1 if rng.random() < 0.5 else -1
                others = group_onsets[np.abs(group_onsets - e.onset) > 0.05]
                ahead = others[others > e.onset] - e.onset if sign > 0 else e.onset - others[others < e.onset]
                gap = float(ahead.min()) if len(ahead) else (t_end - e.onset if sign > 0 else e.onset)
                cap = cfg.shift_gap_ratio * gap
                lo, hi = cfg.shift_range
                if cap < lo or (sign < 0 and e.onset - lo < 0):
                    continue
                shift = sign * float(rng.uniform(lo, min(hi, cap)))
                kind = "late" if sign > 0 else "early"
                work[e.id] = [replace(e, onset=e.onset + shift), kind, e.id, f"{shift:+.3f}s"]
                used.add(e.id)
                break
        elif etype == "extra":
            for _ in range(50):
                t = float(rng.uniform(onsets.min(), onsets.max() + 0.5))
                near = [r for r in ref if abs(r.onset - t) < 1.0] or list(ref)
                base = near[rng.integers(len(near))]
                pitch = base.pitch + int(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]))
                # 같은 음높이가 가까이 있으면 어느 쪽이 추가음인지 모호 -> 다시 뽑기
                if any(r.pitch == pitch and abs(r.onset - t) < 0.4 for r in ref):
                    continue
                if any(x.pitch == pitch and abs(x.onset - t) < 0.4 for x, _ in extras):
                    continue
                dur = float(rng.uniform(0.15, 0.5))
                extras.append((NoteEvent(pitch=pitch, onset=t, duration=dur, velocity=70), _measure_at(ref, t)))
                break

    # perf 음표 + 라벨 정보 (기준 시간축)
    items = []  # (event, kind, ref_id, detail, measure)
    for e_ref in ref:
        ev, kind, rid, detail = work[e_ref.id]
        items.append((ev, kind, rid, detail, e_ref.measure))
    for ev, m in extras:
        items.append((ev, "extra", None, "", m))

    # 지터 + 세기 변화 + 템포 변화
    scale = float(rng.uniform(*cfg.tempo_scale))
    offset = float(rng.uniform(*cfg.offset))
    drift = float(rng.uniform(*cfg.drift))

    def warp(t):
        return offset + scale * (t + drift * t * t / t_end)

    def warp_rate(t):
        return scale * (1 + 2 * drift * t / t_end)

    perf_items = []
    for ev, kind, rid, detail, m in items:
        if ev is None:
            continue
        # 정답 라벨(오류 아님 / 타이밍 오류)이 지터로 뒤바뀌지 않도록 클립,
        # 타이밍 오류 음표에는 지터를 넣지 않음 (편차 = shift x 템포 배율 로 명확하게)
        jit = float(np.clip(rng.normal(0, cfg.jitter_std), -cfg.jitter_clip, cfg.jitter_clip))
        if kind in ("early", "late"):
            jit = 0.0
        t = max(0.0, ev.onset + jit)
        vel = int(np.clip((ev.velocity or 80) + rng.integers(-cfg.velocity_jitter, cfg.velocity_jitter + 1), 1, 127))
        new = replace(ev, onset=float(warp(t)), duration=float(ev.duration * warp_rate(t)),
                      velocity=vel, measure=None, beat=None, id=None)
        perf_items.append((new, kind, rid, detail, m))

    perf_items.sort(key=lambda x: (x[0].onset, x[0].pitch))
    perf, labels = [], []
    for k, (ev, kind, rid, detail, m) in enumerate(perf_items):
        pid = f"p{k}"
        perf.append(replace(ev, id=pid))
        if kind != "correct":
            labels.append(Label(kind, rid, pid, m, detail))
    for ev, kind, rid, detail, m in items:
        if kind == "missing":
            labels.append(Label("missing", rid, None, m))

    params = {**asdict(cfg), "scale": scale, "offset": offset, "drift": drift}
    params = {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}
    return SynthCase(list(ref), perf, labels, params)


def save_case(case: SynthCase, path_stem: Path, tempo: float = 120.0) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    save_midi(case.perf, path_stem.with_suffix(".mid"), tempo=tempo)
    data = {
        "labels": [asdict(l) for l in case.labels],
        "perf_ids_in_midi_order": [e.id for e in sort_events(case.perf)],
        "params": case.params,
    }
    path_stem.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv=None):
    from src import fixtures

    ap = argparse.ArgumentParser(description="합성 오류 연주 데이터셋 생성")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--n", type=int, default=20, help="오류 비율별 케이스 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--tempo-scale", type=float, nargs=2, default=[0.85, 1.2])
    ap.add_argument("--offset", type=float, nargs=2, default=[0.0, 1.5])
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    for song, events in fixtures.songs().items():
        ref = prepare_reference(events, fixtures.TEMPO)
        for rate in args.rates:
            cfg = SynthConfig(error_rate=rate, tempo_scale=tuple(args.tempo_scale), offset=tuple(args.offset))
            for k in range(args.n):
                case = make_case(ref, cfg, rng)
                save_case(case, args.out / song / f"rate{rate:g}" / f"case{k:03d}", tempo=fixtures.TEMPO)
        print("wrote", args.out / song)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# 실제 연주에 오류 주입 (실험 3b)
# ---------------------------------------------------------------------------

def inject_errors(
    ref: Sequence[NoteEvent],
    perf: Sequence[NoteEvent],
    matched: dict[str, NoteEvent],
    time_map,
    cfg: SynthConfig,
    rng: np.random.Generator,
    known: Sequence[Label] = (),
) -> tuple[list[NoteEvent], list[Label]]:
    """실제 연주(전사 MIDI)에 합성 오류를 넣는다.

    - matched: 기준 id -> 맞게 친 연주 음표 (비교 결과 correct 인 짝). 오류는 이 음표들에만 넣음
    - time_map: 기준 -> 연주 시간 (타이밍 오류 크기를 국소 템포에 맞춰 환산)
    - known: 원래 연주에 이미 있는 (확인된) 차이 -> 정답 라벨에 그대로 포함
    반환: (새 연주 음표, 정답 라벨). 기존 연주 음표 id 유지, 추가음 id 는 "x0", "x1" ...
    """
    ref = sort_events(ref)
    by_id = {e.id: e for e in ref}
    n_err = max(1, int(round(cfg.error_rate * len(ref)))) if cfg.error_rate > 0 else 0
    cand = [rid for rid in matched]
    rng.shuffle(cand)
    perf_by_id = {e.id: e for e in perf}
    perf_on = np.array(sorted({round(e.onset, 3) for e in perf}))
    labels = list(known)
    used: set[str] = set()
    extras: list[NoteEvent] = []
    types = list(rng.choice(cfg.error_types, size=n_err))
    it = iter(cand)

    def next_free():
        for rid in it:
            if rid not in used:
                return rid
        return None

    for etype in types:
        if etype == "extra":
            for _ in range(50):
                t = float(rng.uniform(perf_on.min(), perf_on.max()))
                near = [e for e in perf if abs(e.onset - t) < 1.0]
                if not near:
                    continue
                base = near[rng.integers(len(near))]
                pitch = base.pitch + int(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]))
                if any(e.pitch == pitch and abs(e.onset - t) < 0.4 for e in list(perf) + extras):
                    continue
                vel = int(np.median([e.velocity for e in near]))
                x = NoteEvent(pitch=pitch, onset=t, duration=float(rng.uniform(0.15, 0.5)), velocity=vel,
                              id=f"x{len(extras)}")
                extras.append(x)
                ref_t = float(time_map.inverse(t))
                m = next((e.measure for e in reversed(ref) if e.onset <= ref_t + 1e-6), ref[0].measure)
                labels.append(Label("extra", None, x.id, m))
                break
            continue
        for _ in range(20):
            rid = next_free()
            if rid is None:
                break
            r, p = by_id[rid], perf_by_id[matched[rid].id]
            if etype == "pitch":
                delta = int(rng.choice(cfg.pitch_deltas, p=cfg.pitch_delta_probs))
                same_time = {e.pitch for e in perf if abs(e.onset - p.onset) < 0.05}
                if not (21 <= p.pitch + delta <= 108) or p.pitch + delta in same_time:
                    continue
                perf_by_id[p.id] = replace(p, pitch=p.pitch + delta)
                labels.append(Label("pitch", rid, p.id, r.measure, f"{delta:+d}"))
            elif etype == "missing":
                perf_by_id.pop(p.id)
                labels.append(Label("missing", rid, None, r.measure))
            elif etype == "timing":
                sign = 1 if rng.random() < 0.5 else -1
                rate = float(time_map.slope(r.onset))            # 기준 1초 = 연주 rate 초
                others = perf_on[np.abs(perf_on - p.onset) > 0.05]
                ahead = others[others > p.onset] - p.onset if sign > 0 else p.onset - others[others < p.onset]
                if not len(ahead):
                    continue
                cap = cfg.shift_gap_ratio * float(ahead.min())
                lo, hi = cfg.shift_range[0] * rate, cfg.shift_range[1] * rate
                if cap < lo:
                    continue
                shift = sign * float(rng.uniform(lo, min(hi, cap)))
                perf_by_id[p.id] = replace(p, onset=p.onset + shift)
                labels.append(Label("late" if sign > 0 else "early", rid, p.id, r.measure, f"{shift:+.3f}s"))
            used.add(rid)
            break
    new = sorted(list(perf_by_id.values()) + extras, key=lambda e: (e.onset, e.pitch))
    return new, labels
