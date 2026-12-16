"""Select an unseen calibration and test panel from the pinned MAESTRO-E index."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import wave

from experiments.maestro_e_pilot_data import DIAGNOSTIC, FIELDS, MANIFEST as PILOT
from experiments.maestro_e_verifier_data import AMBIGUOUS_WORKS, MANIFEST as VERIFIER, catalogue_work
from src.maestro_e_fetch import (
    INDEX_SHA256, INDEX_URL, REPO, REVISION, ROOT, fetch_sample, open_remote, read_index, verify_cached,
)


MANIFEST = VERIFIER.parent.parent / "maestro_e_concordance" / "manifest.csv"
QUOTAS = {"validation": 8, "test": 10}
OUTPUTS = MANIFEST.parents[2] / "outputs"
# The index assigns several successive D numbers to "Sonata in C Major".
# D780 also refers to a collection, represented by multiple Op. 94 numbers.
AMBIGUOUS = AMBIGUOUS_WORKS | {("Franz Schubert", "d", str(n)) for n in (780, 840, 841, 842, 843)}


def recording_group(sample_id, year):
    """The recording year and source participant slot, grouped across rounds."""
    source = sample_id.lower()
    match = (re.search(r"--audio(?:-from_mp3)?_(\d+)_r\d", source)
             or re.search(r"unprocessed_(\d+)_r\d_2011", source))
    if match:
        return f"{year}-{int(match[1]):02d}"
    return None


def select(index):
    with PILOT.open(encoding="utf-8") as pilot, VERIFIER.open(encoding="utf-8") as verifier:
        previous = [*csv.DictReader(pilot), *csv.DictReader(verifier)]
    old_ids = {r["sample_id"] for r in previous}
    old_titles = {(r["composer"], r["title"]) for r in previous} | {DIAGNOSTIC}
    used_works = {catalogue_work(*title) for title in old_titles} | AMBIGUOUS | {None}
    used_groups = {None}
    official = defaultdict(set)
    candidates = []
    for i in index["midi_filename"]:
        composer, title = index["canonical_composer"][i], index["canonical_title"][i]
        sample = Path(index["midi_filename"][i]).stem
        split, duration = index["split"][i], index["duration"][i]
        key = catalogue_work(composer, title)
        official[key].add(split)
        group = recording_group(sample, index["year"][i])
        if sample in old_ids or (composer, title) == DIAGNOSTIC:
            used_groups.add(group)
        if (key not in used_works and group and split in QUOTAS and "/" not in composer
                and (composer, title) not in old_titles and 40 <= duration <= 420):
            candidates.append((split, composer, duration, sample, title, key, group))

    rows = []
    for split, quota in QUOTAS.items():
        composers = Counter()
        for _ in range(quota):
            eligible = [r for r in candidates if r[0] == split and r[5] not in used_works
                        and official[r[5]] == {split} and r[6] not in used_groups]
            if not eligible:
                raise ValueError(f"Insufficient unseen works and recording groups for {split}")
            _, composer, duration, sample, title, key, group = min(
                eligible, key=lambda r: (composers[r[1]], r[2], r[3]))
            rows.append(dict(sample_id=sample, split=split, composer=composer, title=title,
                             duration_s=f"{duration:.6f}", revision=REVISION,
                             catalogue_key="/".join(key), recording_group=group))
            composers[composer] += 1
            used_works.add(key)
            used_groups.add(group)
    return rows


def audit(rows):
    import numpy as np
    import pretty_midi

    with PILOT.open(encoding="utf-8") as pilot, VERIFIER.open(encoding="utf-8") as verifier:
        previous_ids = {r["sample_id"] for r in [*csv.DictReader(pilot), *csv.DictReader(verifier)]}
    # Compare exact files with the original experiments, including the pilot diagnostic.
    content_hashes = {"score.mid": set(), "performance.wav": set()}
    for path in ROOT.glob("*/provenance.json"):
        earlier = json.loads(path.read_bytes())
        title = (earlier["maestro"]["canonical_composer"], earlier["maestro"]["canonical_title"])
        if (earlier["repository"] == REPO and earlier["revision"] == REVISION
                and (path.parent.name in previous_ids or title == DIAGNOSTIC)):
            for name, seen in content_hashes.items():
                seen.add(earlier["files"][name]["sha256"])
    prior_counts = {name: len(seen) for name, seen in content_hashes.items()}
    runtime = None
    stats = {}
    for split, quota in QUOTAS.items():
        panel = [r for r in rows if r["split"] == split]
        if len(panel) != quota:
            raise ValueError(f"Unexpected number of works in {split}")
        counts = dict(works=quota, composers=sorted({r["composer"] for r in panel}),
                      source_files_verified=0, audio_seconds=0.0, score_notes=0,
                      transcribed_piano_notes=0, feature_archives_checked=0)
        for row in panel:
            sid = row["sample_id"]
            source = ROOT / sid
            verify_cached(source)
            origin = json.loads((source / "provenance.json").read_bytes())
            for name, seen in content_hashes.items():
                digest = origin["files"][name]["sha256"]
                if digest in seen:
                    raise ValueError(f"Exact repeat of {name}: {sid}")
                seen.add(digest)
            original = origin["maestro"]
            if (original["canonical_composer"], original["canonical_title"], original["split"]) != (
                    row["composer"], row["title"], split):
                raise ValueError(f"Provenance does not match selected composition: {sid}")
            trans = OUTPUTS / "maestro_e_baseline" / sid
            record = json.loads((trans / "transkun.json").read_bytes())
            settings = {key: record[key] for key in (
                "device", "cuda", "torch", "transkun", "cuda_visible_devices", "checkpoint_sha256", "config_sha256")}
            if runtime is not None and settings != runtime:
                raise ValueError(f"Mixed transcription runtimes: {sid}")
            runtime = settings
            with wave.open(str(source / "performance.wav")) as audio:
                duration = audio.getnframes() / audio.getframerate()
                rate = audio.getframerate()
            if (record["input_sha256"] != origin["files"]["performance.wav"]["sha256"]
                    or record["input"] != "performance.wav" or record["input_rate"] != rate
                    or record["duration_seconds"] != duration or record["transkun"] != "2.0.1"):
                raise ValueError(f"Transcription source mismatch: {sid}")
            midi = trans / "transkun.mid"
            if hashlib.sha256(midi.read_bytes()).hexdigest() != record["midi_sha256"]:
                raise ValueError(f"Transcription content changed: {sid}")
            scores = pretty_midi.PrettyMIDI(str(source / "score.mid")).instruments
            played = pretty_midi.PrettyMIDI(str(midi)).instruments
            if (len(scores) != 1 or len(played) != 1 or any(i.is_drum or i.program for i in scores + played)
                    or len(played[0].notes) != record["piano_notes"]):
                raise ValueError(f"Score or transcription piano track mismatch: {sid}")
            with np.load(OUTPUTS / "maestro_e_verifier_features" / f"{sid}.npz", allow_pickle=False) as features:
                if features["sample_id"].item() != sid or features["transcription_sha256"].item() != record["midi_sha256"]:
                    raise ValueError(f"Feature archive identity mismatch: {sid}")
            counts["audio_seconds"] += duration
            counts["score_notes"] += len(scores[0].notes)
            counts["transcribed_piano_notes"] += len(played[0].notes)
            counts["feature_archives_checked"] += 1
            counts["source_files_verified"] += len(origin["files"])
        counts["audio_seconds"] = round(counts["audio_seconds"], 6)
        stats[split] = counts
    report = dict(repository=REPO, revision=REVISION, index_sha256=INDEX_SHA256,
                  manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), transcriber=runtime,
                  prior_unique_files_compared=prior_counts,
                  distinct_catalogue_keys=len({r["catalogue_key"] for r in rows}),
                  distinct_recording_groups=len({r["recording_group"] for r in rows}), splits=stats)
    (MANIFEST.parent / "data_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="Local copy of the pinned index")
    parser.add_argument("--fetch", action="store_true", help="Download the selected upstream assets")
    parser.add_argument("--audit", action="store_true", help="Verify local files, transcriptions and feature identities")
    args = parser.parse_args()
    if args.index:
        contents = args.index.read_bytes()
    else:
        with open_remote(INDEX_URL) as source:
            contents = source.read()
    rows = select(read_index(contents))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8", newline="") as stream:
            if list(csv.DictReader(stream)) != rows:
                raise ValueError(f"Saved panel differs from the pinned selection: {MANIFEST}")
    else:
        with MANIFEST.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*FIELDS, "catalogue_key", "recording_group"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)} works in {MANIFEST}", flush=True)
    if args.fetch:
        def fetch(row):
            return fetch_sample(row["sample_id"], index_contents=contents)

        with ThreadPoolExecutor(max_workers=3) as executor:
            for path in executor.map(fetch, rows):
                print(path.name, flush=True)
    if args.audit:
        audit(rows)


if __name__ == "__main__":
    main()
