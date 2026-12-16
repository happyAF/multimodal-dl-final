"""Select new catalogue-identified works for the GPU candidate verifier."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import unicodedata

from experiments.maestro_e_pilot_data import DIAGNOSTIC, FIELDS, MANIFEST as PILOT
from src.maestro_e_fetch import INDEX_URL, REVISION, fetch_sample, open_remote, read_index


MANIFEST = PILOT.parent.parent / "maestro_e_verifier" / "manifest.csv"
QUOTAS = {"train": 24, "validation": 6, "test": 6}
# The pinned index assigns D.960 to sonatas in B-flat major, A and C minor.
AMBIGUOUS_WORKS = {("Franz Schubert", "d", "960")}


def catalogue_work(composer, title):
    """Unify catalogue-number aliases within composer; skip ambiguous collections."""
    normalized = unicodedata.normalize("NFKC", title).casefold()
    if re.search(r"\b(?:and|und)\s+\d|\d\s*[,;&/]\s*\d|\d\s*[-–]\s*\d", normalized):
        return None
    patterns = (
        ("bwv", r"\bbwv\s*\.?\s*(\d+)"),
        ("hob-xvi", r"\bhob\.?\s*xvi\s*:\s*(\d+)"),
        ("k", r"\bk\.?\s*(\d+)"),
        ("d", r"\bd\.?\s*(\d{3,4})"),
        ("op", r"\bop\.?\s*(\d+)\s*,?\s*nos?\.?\s*(\d+)"),
    )
    for catalogue, pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            return (composer.split(" / ")[0], catalogue, *match.groups())
    return None


def select(index):
    records = [{k: col[i] for k, col in index.items()} for i in index["midi_filename"]]
    official = defaultdict(set)
    for row in records:
        key = catalogue_work(row["canonical_composer"], row["canonical_title"])
        if key:
            official[key].add(row["split"])
    with PILOT.open(encoding="utf-8") as stream:
        pilot = list(csv.DictReader(stream))
    excluded = {(r["composer"], r["title"]) for r in pilot} | {DIAGNOSTIC}
    used = {catalogue_work(*pair) for pair in excluded} | AMBIGUOUS_WORKS
    chosen = []
    for split, quota in QUOTAS.items():
        composers = Counter()
        candidates = []
        for row in records:
            composer, title = row["canonical_composer"], row["canonical_title"]
            key = catalogue_work(composer, title)
            if (row["split"] == split and 40 <= row["duration"] <= 180
                    and "/" not in composer and (composer, title) not in excluded
                    and key is not None and official[key] == {split} and key not in used):
                candidates.append((row, key))
        for _ in range(quota):
            remaining = [(r, key) for r, key in candidates if key not in used]
            if not remaining:
                raise ValueError(f"Too few distinct eligible works for {split}")
            row, key = min(remaining, key=lambda item: (
                composers[item[0]["canonical_composer"]], item[0]["duration"], item[0]["midi_filename"]))
            composer = row["canonical_composer"]
            chosen.append(dict(sample_id=Path(row["midi_filename"]).stem, split=split,
                               composer=composer, title=row["canonical_title"],
                               duration_s=f"{row['duration']:.6f}", revision=REVISION))
            composers[composer] += 1
            used.add(key)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="Use a local copy of the pinned index")
    parser.add_argument("--fetch", action="store_true", help="Fetch the selected 36 sample bundles")
    args = parser.parse_args()
    if args.index:
        contents = args.index.read_bytes()
    else:
        with open_remote(INDEX_URL) as stream:
            contents = stream.read()
    rows = select(read_index(contents))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} works in {MANIFEST}", flush=True)
    if args.fetch:
        for row in rows:
            print(row["split"], row["sample_id"], flush=True)
            fetch_sample(row["sample_id"], index_contents=contents)


if __name__ == "__main__":
    main()
