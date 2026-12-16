"""Select the eight-work pilot from MAESTRO-E's pinned index and optionally fetch it."""

import argparse
from collections import defaultdict
import csv
import io
from pathlib import Path

from src.maestro_e_fetch import INDEX_URL, REVISION, fetch_sample, open_remote, read_index


MANIFEST = Path(__file__).resolve().parent / "results" / "maestro_e_pilot" / "manifest.csv"
DIAGNOSTIC = ("Domenico Scarlatti", "Sonata in D Major, K. 118")
COUNTS = {"train": 4, "validation": 2, "test": 2}
FIELDS = ["sample_id", "split", "composer", "title", "duration_s", "revision"]


def select_pilot(index):
    rows = [{field: col[key] for field, col in index.items()} for key in index["midi_filename"]]
    official_splits = defaultdict(set)
    for row in rows:
        official_splits[(row["canonical_composer"], row["canonical_title"])].add(row["split"])
    shortest_first = sorted(rows, key=lambda r: (r["duration"], r["midi_filename"]))
    used_works = {DIAGNOSTIC}
    chosen = []
    for split, quota in COUNTS.items():
        composers = set()
        for row in shortest_first:
            if row["split"] != split or not 40 <= row["duration"] <= 150:
                continue
            composer, title = row["canonical_composer"], row["canonical_title"]
            work = (composer, title)
            if work in used_works or composer in composers or len(official_splits[work]) != 1:
                continue
            chosen.append({
                "sample_id": Path(row["midi_filename"]).stem, "split": split, "composer": composer,
                "title": title, "duration_s": f"{row['duration']:.6f}", "revision": REVISION,
            })
            used_works.add(work)
            composers.add(composer)
            if len(composers) == quota:
                break
        else:
            raise ValueError(f"Insufficient distinct eligible works for {split}")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="Use a locally cached pinned maestro-v3.0.0.json")
    parser.add_argument("--fetch", action="store_true", help="Download exactly the eight selected sample bundles")
    args = parser.parse_args()
    if args.index:
        contents = args.index.read_bytes()
    else:
        with open_remote(INDEX_URL) as source:
            contents = source.read()
    selected = select_pilot(read_index(contents))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(selected)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(buffer.getvalue(), encoding="utf-8")
    print(MANIFEST, flush=True)
    if args.fetch:
        for row in selected:
            print(f"{row['split']} {row['sample_id']}", flush=True)
            fetch_sample(row["sample_id"], index_contents=contents)


if __name__ == "__main__":
    main()
