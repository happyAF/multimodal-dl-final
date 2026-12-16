from dataclasses import replace

import pytest
from music21 import corpus, meter, note, stream, tempo

from src import fixtures
from src.compare import compare
from src.events import load_midi, sort_events
from src.score import ScoreRenderer, highlight_css, inject_style, load_score


@pytest.fixture(scope="module")
def score_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("scores")
    return {p.stem: p for p in fixtures.write_score_fixtures(d)}


@pytest.fixture(scope="module")
def midi_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("midi")
    return {p.stem: p for p in fixtures.write_fixtures(d)}


# --- MusicXML -> NoteEvent ---------------------------------------------------

@pytest.mark.parametrize("name", list(fixtures.songs()))
def test_score_matches_midi_fixture(name, score_files, midi_files):
    """같은 곡을 MusicXML 경로와 MIDI 경로로 읽은 결과가 일치하는지."""
    sd = load_score(score_files[name])
    mid = load_midi(midi_files[name])
    assert len(sd.events) == len(mid)
    for s, m in zip(sort_events(sd.events), sort_events(mid)):
        assert s.pitch == m.pitch
        assert s.onset == pytest.approx(m.onset, abs=2e-3)
        assert (s.measure, s.beat) == (m.measure, m.beat)
        assert s.qpos == pytest.approx(m.qpos, abs=1e-3)
        # 악보 길이 = MIDI 픽스처 길이 / legato(0.95)
        assert s.duration == pytest.approx(m.duration / 0.95, rel=0.01)
    assert sd.tempo_map.segments == [(0.0, fixtures.TEMPO)]


def test_twohand_tracks(score_files):
    sd = load_score(score_files["twinkle_twohand"])
    assert {e.track for e in sd.events} == {0, 1}
    assert sum(e.track == 1 for e in sd.events) == 72  # 화음 24개 x 3음


def test_bach_chorale_against_music21_midi(tmp_path):
    """외부 악보(바흐 코랄, 4성부, 못갖춘마디)를 music21 MIDI 내보내기 결과와 교차 검증."""
    s = corpus.parse("bach/bwv66.6")
    sd = load_score(s)
    mid_path = s.write("midi", fp=str(tmp_path / "bwv.mid"))
    mid = load_midi(mid_path, annotate=False)
    assert len(sd.events) == len(mid)
    a = sorted((round(e.onset, 2), e.pitch) for e in sd.events)
    b = sorted((round(e.onset, 2), e.pitch) for e in mid)
    assert a == b
    first = sort_events(sd.events)[0]
    assert first.measure == 0 and first.beat == 4.0   # 못갖춘마디: 0마디 4박에서 시작
    assert len({e.track for e in sd.events}) == 4


def test_tie_merged_and_grace_skipped():
    p = stream.Part()
    p.append(meter.TimeSignature("4/4"))
    p.append(tempo.MetronomeMark(number=60))
    g = note.Note("C5").getGrace()
    p.append(g)
    p.append(note.Note("D4", quarterLength=1))
    p.append(note.Note("E4", quarterLength=1))
    f1 = note.Note("F4", quarterLength=2)
    f2 = note.Note("F4", quarterLength=1)
    from music21 import tie
    f1.tie, f2.tie = tie.Tie("start"), tie.Tie("stop")
    p.append(f1)
    p.append(f2)
    p.append(note.Note("G4", quarterLength=3))
    sd = load_score(stream.Score([p.makeMeasures()]))
    names = [(e.name, e.measure, e.beat, round(e.duration, 3)) for e in sd.events]
    assert names == [("D4", 1, 1.0, 1.0), ("E4", 1, 2.0, 1.0), ("F4", 1, 3.0, 3.0), ("G4", 2, 2.0, 3.0)]
    assert sd.skipped_grace == 1


# --- Verovio 연결 --------------------------------------------------------------

@pytest.mark.parametrize("name", list(fixtures.songs()))
def test_verovio_link_all(name, score_files):
    sd = load_score(score_files[name])
    r = ScoreRenderer(score_files[name])
    mapping = r.link(sd.events)
    assert len(mapping) == len(sd.events)
    assert len(set(mapping.values())) == len(mapping)
    svg = r.svg_pages()[0]
    for vid in list(mapping.values())[:5]:
        assert f'id="{vid}"' in svg


def test_verovio_link_bach(tmp_path):
    s = corpus.parse("bach/bwv66.6")
    p = s.write("musicxml", fp=str(tmp_path / "bwv.musicxml"))
    sd = load_score(p)
    mapping = ScoreRenderer(p).link(sd.events)
    assert len(mapping) == len(sd.events)


def test_verovio_ids_deterministic(score_files):
    a = ScoreRenderer(score_files["ode_melody"])._notes
    b = ScoreRenderer(score_files["ode_melody"])._notes
    assert a == b


def test_highlight_injects_style():
    svg = '<?xml version="1.0"?><svg xmlns="x" width="1"><g id="n1"/></svg>'
    out = inject_style(svg, highlight_css({"n1": "#d03b3b"}))
    assert out.index("<style>") > out.index("<svg")
    assert "g#n1" in out and "#d03b3b" in out


def test_measure_range(score_files):
    full = load_score(score_files["twinkle_twohand"]).events
    part = load_score(score_files["twinkle_twohand"], measures=(5, 8)).events
    assert {e.measure for e in part} == {5, 6, 7, 8}
    assert len(part) == sum(5 <= e.measure <= 8 for e in full)
    r = ScoreRenderer(score_files["twinkle_twohand"], measures=(5, 8))
    assert len(r.link(part)) == len(part)


def test_excerpt_performance(score_files):
    """곡 일부(5~8마디)만 연주한 경우: 해당 범위를 기준으로 잡으면 오류 없음."""
    part = load_score(score_files["twinkle_twohand"], measures=(5, 8)).events
    perf = [replace(e, onset=(e.onset - part[0].onset) * 1.1 + 0.3, velocity=80) for e in part]
    assert [x for x in compare(part, perf).results if x.kind != "correct"] == []


CLEMENTI = fixtures.Path("data/scores/clementi-sonatina-op36no1-1st.mxl")


@pytest.mark.skipif(not CLEMENTI.exists(), reason="사용자 악보 없음")
def test_clementi_loads_and_links():
    sd = load_score(CLEMENTI)
    assert len(sd.events) > 300 and sd.skipped_grace == 0
    assert len(ScoreRenderer(CLEMENTI).link(sd.events)) == len(sd.events)
    part = load_score(CLEMENTI, measures=(1, 8)).events
    assert len(ScoreRenderer(CLEMENTI, measures=(1, 8)).link(part)) == len(part)


# --- 악보 기준 비교 파이프라인 ---------------------------------------------------

def test_compare_score_reference(score_files):
    ref = load_score(score_files["twinkle_twohand"]).events
    perf = [replace(e, velocity=80) for e in ref]
    perf = [e for e in perf if not (e.measure == 4 and e.beat == 3.0 and e.track == 0)]  # 4마디 3박 C5 누락
    perf = [replace(e, onset=e.onset * 1.2 + 0.5, duration=e.duration * 1.2 * 0.9) for e in perf]
    res = compare(ref, perf)
    errs = [(x.kind, x.measure, x.ref.name) for x in res.results if x.kind != "correct"]
    assert errs == [("missing", 4, "C5")]


def test_unroll_repeats_order_and_ids():
    from src.score import source_id, unroll
    ev = load_score(CLEMENTI).events if CLEMENTI.exists() else None
    if ev is None:
        pytest.skip("clementi score missing")
    u = unroll(ev, [(1, 2), (1, 2), (3, 3)])
    n12 = sum(1 for e in ev if e.measure in (1, 2))
    n3 = sum(1 for e in ev if e.measure == 3)
    assert len(u) == 2 * n12 + n3
    assert [e.measure for e in u][:n12] == [e.measure for e in u][n12:2 * n12]
    assert all(source_id(e.id) in {x.id for x in ev} for e in u)
    on = [e.onset for e in u]
    assert on == sorted(on)
    # 두 번째 회차는 첫 회차의 3마디가 시작될 시각에 시작
    first_m3 = min(e.onset for e in ev if e.measure == 3) - min(e.onset for e in ev)
    assert abs(min(e.onset for e in u if e.id.startswith("1.")) - first_m3) < 1e-6


def test_report_html_smoke(tmp_path):
    from dataclasses import replace
    from src.events import save_midi
    from src.report import render
    score = fixtures.Path("data/scores/ode_melody.musicxml")
    if not score.exists():
        pytest.skip("fixture score missing")
    ref = load_score(score).events
    perf = [replace(e, pitch=e.pitch + 2) if i == 3 else e for i, e in enumerate(ref) if i != 7]
    mid = tmp_path / "perf.mid"
    save_midi(perf, mid)
    out = render(score, mid, out=tmp_path / "r.html")
    page = out.read_text(encoding="utf-8")
    assert "<svg" in page and '"kind": "pitch"' in page and '"kind": "missing"' in page
    assert "__DATA__" not in page and "__SVG__" not in page
