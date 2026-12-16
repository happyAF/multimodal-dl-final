"""Evaluate the existing DTW matcher on downloaded MAESTRO-E performances.

Run from the project root with python -m experiments.maestro_e_baseline SAMPLE.
The default oracle uses the supplied performance MIDI. For an audio baseline,
pass --transcription with a MIDI transcribed independently from performance.wav.
Use --manifest for an audio-only baseline over every listed performance.
"""

import argparse
import csv
import hashlib
import json
import wave
from collections import defaultdict
from math import isfinite
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
METRIC = "one-to-one exact pitch and onset within 50 ms in performance seconds"
WINDOW_SECONDS = 5
GUARD_SECONDS = 0.05


def matched_onsets(predicted, labelled, tolerance):
    """Maximum number of one-to-one, same-pitch onset matches within tolerance."""
    def group_by_pitch(events):
        grouped = defaultdict(list)
        for pitch, onset in events:
            grouped[pitch].append(onset)
        return grouped

    targets = group_by_pitch(labelled)
    matches = 0
    for pitch, onsets in group_by_pitch(predicted).items():
        # A target earlier than this prediction's window is unreachable by
        # every later prediction. Take the earliest feasible target otherwise.
        target_times = sorted(targets[pitch])
        j = 0
        for onset in sorted(onsets):
            while j < len(target_times) and target_times[j] < onset - tolerance:
                j += 1
            if j < len(target_times) and target_times[j] <= onset + tolerance:
                matches += 1
                j += 1
    return matches


def error_onsets(comparison):
    events = {"missing": [], "extra": []}
    for row in comparison.results:
        # The generator applies expressive timing before deleting notes.
        # Both label tracks are timestamped in seconds on the performance side.
        if row.kind in ("missing", "pitch"):
            expected_time = float(comparison.time_map(row.ref.onset))
            events["missing"].append((row.ref.pitch, expected_time))
        if row.kind in ("extra", "pitch"):
            events["extra"].append((row.perf.pitch, row.perf.onset))
    return events


def metrics(tp, fp, fn):
    from src.evaluate import prf

    precision, recall, f1 = prf(tp, fp, fn)
    rates = {"precision": precision, "recall": recall, "f1": f1}
    return {"tp": tp, "fp": fp, "fn": fn,
            **{k: round(v, 4) if isfinite(v) else None for k, v in rates.items()}}


def active_clean_windows(duration, correct, errors):
    """Select complete five-second bins with a correct onset and no nearby labelled error."""
    starts = range(0, int(duration) - WINDOW_SECONDS + 1, WINDOW_SECONDS)
    return [[s, s + WINDOW_SECONDS] for s in starts
            if any(s <= t < s + WINDOW_SECONDS for t in correct)
            and not any(s - GUARD_SECONDS <= t <= s + WINDOW_SECONDS + GUARD_SECONDS for t in errors)]


def count_alerts(windows, events):
    return {kind: sum(any(start <= t < end for start, end in windows) for _, t in notes)
            for kind, notes in events.items()}


def evaluate(sample, transcription=None, measure_clean=False):
    from src.compare import compare
    from src.events import load_midi

    oracle_path = sample / "performance.mid"
    if transcription is not None and transcription.samefile(oracle_path):
        raise ValueError("Omit --transcription to run the supplied performance MIDI as an oracle.")
    performance_path = oracle_path if transcription is None else transcription
    score = load_midi(sample / "score.mid", annotate=False)
    performance = load_midi(performance_path, annotate=False)
    comparison = compare(score, performance)
    predictions = error_onsets(comparison)
    output = {
        "sample": sample.name,
        "method": "MIDI oracle + DTW" if transcription is None else "audio transcription + DTW",
        "performance_input": performance_path.name,
        "score_notes": len(score),
        "performance_notes": len(performance),
        "metric": METRIC,
        "classes": {},
    }
    errors = []
    for kind, predicted in predictions.items():
        labelled = [(n.pitch, n.onset) for n in load_midi(sample / f"{kind}.mid", annotate=False)]
        errors.extend(onset for _, onset in labelled)
        tp = matched_onsets(predicted, labelled, tolerance=0.05)
        fp, fn = len(predicted) - tp, len(labelled) - tp
        output["classes"][kind] = metrics(tp, fp, fn)
    if measure_clean:
        correct = [n.onset for n in load_midi(sample / "correct.mid", annotate=False)]
        with wave.open(str(sample / "performance.wav"), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
        windows = active_clean_windows(duration, correct, errors)
        output["clean"] = {"windows_s": windows, "alerts": count_alerts(windows, predictions)}
    return output


def pool(rows):
    return metrics(*(sum(row[key] for row in rows) for key in ("tp", "fp", "fn")))


def evaluate_manifest(manifest, data_root, transcriptions):
    by_id = {}
    groups = defaultdict(list)
    model = None
    with manifest.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            sample_id, split = row["sample_id"], row["split"]
            if not sample_id or Path(sample_id).name != sample_id or sample_id in {".", ".."} or sample_id in by_id:
                raise ValueError(f"Invalid or duplicate sample ID: {sample_id}")
            sample = data_root / sample_id
            provenance = json.loads((sample / "provenance.json").read_text())
            transcribed = transcriptions / sample_id
            midi = transcribed / "transkun.mid"
            record = json.loads((transcribed / "transkun.json").read_text())
            if (record["input"] != "performance.wav"
                    or record["input_sha256"] != provenance["files"]["performance.wav"]["sha256"]
                    or record["midi_sha256"] != hashlib.sha256(midi.read_bytes()).hexdigest()):
                raise ValueError(f"Transcription provenance mismatch: {sample_id}")
            if provenance["sample_id"] != sample_id or provenance["maestro"]["split"] != split:
                raise ValueError(f"MAESTRO split or identity mismatch: {sample_id}")
            settings = {key: record[key] for key in ("transkun", "checkpoint_sha256", "config_sha256",
                        "sample_rate", "segment_seconds", "hop_seconds", "discard_second_half")}
            if model is not None and model != settings:
                raise ValueError("Transkun settings differ across samples")
            model = settings
            result = evaluate(sample, midi, measure_clean=(split == "test"))
            by_id[sample_id] = {"split": split, "score_notes": result["score_notes"],
                                 "transcribed_notes": result["performance_notes"],
                                 "transcription_sha256": record["midi_sha256"], "classes": result["classes"]}
            if "clean" in result:
                by_id[sample_id]["clean"] = result["clean"]
            groups[split].append(result["classes"])
    if not by_id:
        raise ValueError("The manifest has no samples")
    by_split = {}
    for split, results in groups.items():
        classes = {kind: pool([r[kind] for r in results]) for kind in ("missing", "extra")}
        by_split[split] = {"works": len(results), "classes": classes, "micro": pool(classes.values())}
    return {"method": "Transkun + DTW", "metric": METRIC, "transcription_settings": model,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "by_split": by_split, "by_id": by_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("sample", type=Path, nargs="?", help="Downloaded sample directory")
    group.add_argument("--manifest", type=Path, help="CSV containing sample_id and official split")
    parser.add_argument("--transcription", type=Path, help="MIDI inferred from this sample's performance.wav")
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data/maestro_e")
    parser.add_argument("--transcription-root", type=Path, default=PROJECT / "experiments/outputs/maestro_e_baseline")
    parser.add_argument("--out", type=Path, help="Save the printed JSON metrics")
    args = parser.parse_args()
    if args.manifest:
        if args.transcription:
            parser.error("--transcription applies to a single sample only")
        output = evaluate_manifest(args.manifest, args.data_root, args.transcription_root)
    else:
        output = evaluate(args.sample, args.transcription)
    result = json.dumps(output, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
