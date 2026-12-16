from experiments.performance_pairs import pair_rows


def test_repeated_ref_note_keeps_its_distinct_score_position_and_playback_time():
    candidates = {"ref_id": ["1.r4", "0.r4"], "expected_pitch": [38, 38], "played_pitch": [43, 43],
                  "expected_time": [9.8, 3.1], "played_time": [9.85, 3.05]}
    positions = [{"bar": 15, "beat": 3, "pass": 1}, {"bar": 15, "beat": 3, "pass": 0}]
    anchors = [{"id": key, "vid": "same-engraved-note", "pitch": 38} for key in candidates["ref_id"]]
    rows = pair_rows(candidates, positions, anchors, [.3, .5], .5)
    assert [(r["pass"], r["time"], r["vid"], r["retained"]) for r in rows] == [
        (0, 3.05, "same-engraved-note", True), (1, 9.85, "same-engraved-note", False)]
    midi_rows = pair_rows(candidates, positions, [], [.3, .5], .5)
    assert all(row["vid"] is None and row["bar"] == 15 for row in midi_rows)
