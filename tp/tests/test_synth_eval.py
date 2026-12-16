import numpy as np
import pytest

from src import fixtures
from src.compare import compare
from src.evaluate import aggregate, case_counts, prf
from src.synth import SynthConfig, make_case, prepare_reference

import pandas as pd


@pytest.fixture(params=list(fixtures.songs()))
def ref(request):
    return prepare_reference(fixtures.songs()[request.param], fixtures.TEMPO)


def test_no_errors_no_labels(ref):
    case = make_case(ref, SynthConfig(error_rate=0.0), np.random.default_rng(0))
    assert case.labels == []
    assert len(case.perf) == len(ref)


def test_label_counts_and_ids(ref):
    rng = np.random.default_rng(1)
    for _ in range(10):
        case = make_case(ref, SynthConfig(error_rate=0.2), rng)
        perf_ids = {e.id for e in case.perf}
        ref_ids = {e.id for e in ref}
        n_missing = sum(l.kind == "missing" for l in case.labels)
        n_extra = sum(l.kind == "extra" for l in case.labels)
        assert len(case.perf) == len(ref) - n_missing + n_extra
        for l in case.labels:
            if l.kind == "missing":
                assert l.ref_id in ref_ids and l.perf_id is None
            elif l.kind == "extra":
                assert l.ref_id is None and l.perf_id in perf_ids
            else:
                assert l.ref_id in ref_ids and l.perf_id in perf_ids
            assert l.measure is not None


def test_perfect_detector_scores_one(ref):
    """정답 라벨을 그대로 예측으로 바꾸면 F1 = 1 인지 (평가 코드 자체 검증)."""
    from src.errors import NoteResult
    case = make_case(ref, SynthConfig(error_rate=0.2), np.random.default_rng(2))
    rmap = {e.id: e for e in case.ref}
    pmap = {e.id: e for e in case.perf}
    fake = [NoteResult(l.kind, rmap.get(l.ref_id), pmap.get(l.perf_id), None, l.measure, None, 0.0)
            for l in case.labels]
    df = pd.DataFrame(case_counts(fake, case.labels))
    assert (df["fp"] == 0).all() and (df["fn"] == 0).all()


def test_dtw_clean_tempo_high_f1(ref):
    """템포 변화 + 지터가 있어도 오류 10% 수준에서 DTW 검출 F1 이 충분히 높은지 (회귀 방지용)."""
    rng = np.random.default_rng(3)
    cfg = SynthConfig(error_rate=0.1, tempo_scale=(0.85, 1.2), offset=(0, 1.5))
    rows = []
    for _ in range(15):
        case = make_case(ref, cfg, rng)
        rows += case_counts(compare(case.ref, case.perf).results, case.labels)
    agg = aggregate(pd.DataFrame(rows), ["level", "kind"]).set_index(["level", "kind"])
    assert agg.loc[("note", "all"), "f1"] > 0.9
    assert agg.loc[("type", "all"), "f1"] > 0.85


def test_prf():
    assert prf(8, 2, 0) == pytest.approx((0.8, 1.0, 2 * 0.8 / 1.8))
    assert prf(0, 0, 3)[2] == 0.0


def test_inject_errors_on_performance_detected():
    import numpy as np
    from src import fixtures
    from src.compare import compare
    from src.synth import SynthConfig, inject_errors, prepare_reference
    from src.evaluate import case_counts
    ref = prepare_reference(fixtures.songs()["twinkle_twohand"], fixtures.TEMPO)
    base = compare(ref, ref)
    matched = {x.ref.id: x.perf for x in base.results if x.kind == "correct"}
    new, labels = inject_errors(ref, list(ref), matched, base.time_map,
                                SynthConfig(error_rate=0.1, error_types=("pitch", "missing", "extra")),
                                np.random.default_rng(0))
    assert labels and all(l.kind in ("pitch", "missing", "extra") for l in labels)
    assert len(new) == len(ref) - sum(l.kind == "missing" for l in labels) + sum(l.kind == "extra" for l in labels)
    row = next(r for r in case_counts(compare(ref, new).results, labels) if r["level"] == "note")
    assert row["tp"] >= 0.8 * len(labels)
