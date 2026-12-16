from dataclasses import replace

import pytest

from src import fixtures
from src.compare import compare
from src.events import annotate_measures, assign_ids, events_to_pretty_midi, sort_events

BEAT = 60.0 / fixtures.TEMPO  # 0.6 s


def _prep(events, prefix):
    return assign_ids(sort_events(events), prefix=prefix)


def _annotated(ev):
    pm = events_to_pretty_midi(ev, tempo=fixtures.TEMPO)
    return _prep(annotate_measures(sort_events(ev), pm), "r")


@pytest.fixture
def melody():
    return _annotated(fixtures.melody_events())


@pytest.fixture
def twohand():
    return _annotated(fixtures.melody_events() + fixtures.chord_events())


def tempo_warp(events, scale=1.0, offset=0.0):
    return [replace(e, onset=e.onset * scale + offset, duration=e.duration * scale) for e in events]


def errors_only(res):
    return [(x.kind, x.measure) for x in res.results if x.kind != "correct"]


# --- 정상 연주 ---------------------------------------------------------------

@pytest.mark.parametrize("method", ["dtw", "baseline"])
def test_identical(melody, method):
    res = compare(melody, _prep(melody, "p"), method=method)
    assert errors_only(res) == []


@pytest.mark.parametrize("scale,offset", [(1.25, 1.0), (0.8, 0.0), (1.0, 2.5)])
def test_global_tempo_and_offset(melody, scale, offset):
    perf = _prep(tempo_warp(melody, scale, offset), "p")
    assert errors_only(compare(melody, perf)) == []


def test_gradual_tempo_change(melody):
    # 점점 느려짐 (rubato 흉내): t -> t + 0.01 t^2  (끝에서 약 1.8배 느림)
    perf = _prep([replace(e, onset=e.onset + 0.01 * e.onset ** 2) for e in melody], "p")
    assert errors_only(compare(melody, perf)) == []


# --- 오류 유형별 ---------------------------------------------------------------

def test_pitch_error(melody):
    perf = list(melody)
    perf[5] = replace(perf[5], pitch=perf[5].pitch + 2)  # 2마디 2박 A5 -> B5
    res = compare(melody, _prep(perf, "p"))
    assert errors_only(res) == [("pitch", 2)]


def test_missing_note_dtw_vs_baseline(melody):
    perf = melody[:10] + melody[11:]  # 3마디 3박 E5 삭제
    dtw_res = compare(melody, _prep(perf, "p"), method="dtw")
    assert errors_only(dtw_res) == [("missing", 3)]
    # 순서 기반 baseline 은 삭제 이후가 모두 밀려서 오류가 대량 발생
    base_res = compare(melody, _prep(perf, "p"), method="baseline")
    assert len(errors_only(base_res)) > 10


def test_extra_note(melody):
    extra = replace(melody[0], pitch=74, onset=4 * BEAT + 0.3)  # 2마디 1박과 2박 사이 D5
    res = compare(melody, _prep(melody + [extra], "p"))
    assert errors_only(res) == [("extra", 2)]


@pytest.mark.parametrize("shift,kind", [(0.2, "late"), (-0.2, "early")])
def test_timing_error(melody, shift, kind):
    perf = list(melody)
    perf[8] = replace(perf[8], onset=perf[8].onset + shift)  # 3마디 1박 F5
    res = compare(melody, _prep(perf, "p"))
    errs = [x for x in res.results if x.kind != "correct"]
    assert [(x.kind, x.measure) for x in errs] == [(kind, 3)]
    assert errs[0].deviation == pytest.approx(shift, abs=0.03)


def test_small_timing_jitter_is_correct(melody):
    jitter = [0.03, -0.04, 0.02, -0.01, 0.05, -0.03]
    perf = [replace(e, onset=e.onset + jitter[i % len(jitter)]) for i, e in enumerate(melody)]
    assert errors_only(compare(melody, _prep(perf, "p"))) == []


def test_repeated_note_missing(melody):
    # 1마디 첫 C5 C5 중 두 번째 삭제 (반복음 -> DTW 대응이 모호한 경우)
    perf = melody[:1] + melody[2:]
    res = compare(melody, _prep(perf, "p"))
    assert errors_only(res) == [("missing", 1)]


# --- 양손 / 화음 ---------------------------------------------------------------

def test_chord_missing_and_wrong_note(twohand):
    perf = list(twohand)
    # 3마디 1박 왼손 F 화음 (F3 A3 C4) 에서 A3 삭제, 5마디 1박 C 화음 E3 -> F3
    a3 = next(i for i, e in enumerate(perf) if e.measure == 3 and e.beat == 1.0 and e.name == "A3")
    e3 = next(i for i, e in enumerate(perf) if e.measure == 5 and e.beat == 1.0 and e.name == "E3")
    perf[e3] = replace(perf[e3], pitch=53)
    del perf[a3]
    # 화음을 실제처럼 약간 흩뜨림 (±20ms)
    perf = [replace(e, onset=e.onset + (0.02 if e.track == 1 else 0.0)) for e in perf]
    res = compare(twohand, _prep(tempo_warp(perf, 1.1), "p"))
    assert sorted(errors_only(res)) == [("missing", 3), ("pitch", 5)]


def test_combined_errors(melody):
    perf = list(melody)
    perf[20] = replace(perf[20], pitch=perf[20].pitch - 1)     # pitch
    perf[30] = replace(perf[30], onset=perf[30].onset + 0.2)   # late
    del perf[15]                                               # missing
    perf = tempo_warp(perf, 0.9, 0.5)
    res = compare(melody, _prep(perf, "p"))
    assert res.counts["pitch"] == 1
    assert res.counts["late"] == 1
    assert res.counts["missing"] == 1
    assert res.counts["extra"] == 0
    assert res.counts["correct"] == len(melody) - 3


def test_by_measure_summary(melody):
    perf = melody[:10] + melody[11:]
    table = compare(melody, _prep(perf, "p")).by_measure()
    row = table.set_index("measure").loc[3]
    assert row["missing"] == 1 and row["errors"] == 1
    assert table["errors"].sum() == 1


def test_min_velocity_and_free_final_timing():
    from dataclasses import replace
    ref = _annotated(fixtures.melody_events())
    perf = list(ref)
    ghost = replace(ref[5], id="ghost", onset=ref[5].onset + 0.12, velocity=3)
    last = max(perf, key=lambda e: e.onset)
    perf = [replace(e, onset=e.onset + 0.3) if e is last else e for e in perf] + [ghost]
    raw = compare(ref, perf)
    assert raw.counts["extra"] == 1 and raw.counts["late"] == 1
    fixed = compare(ref, perf, min_velocity=10, free_final_timing=True)
    assert fixed.counts["correct"] == len(ref)
    assert sum(v for k, v in fixed.counts.items() if k != "correct") == 0
