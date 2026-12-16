"""Download the matched score, performance and note labels for one MAESTRO-E ID."""

import argparse
import hashlib
import json
import os
import re
import ssl
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


REPO = "ben2002chou/MAESTRO-E"
REVISION = "a19636a7a82682c685340436001fee958ce164d6"
HUB = "https://huggingface.co"
ROOT = Path(__file__).resolve().parents[1] / "data" / "maestro_e"
LABELS = {"correct.mid": "correct_notes", "missing.mid": "removed_notes", "extra.mid": "extra_notes"}
FILES = {"score.mid", "performance.wav", "performance.mid", *LABELS}
INDEX_URL = f"{HUB}/datasets/{REPO}/resolve/{REVISION}/maestro-v3.0.0.json"
INDEX_SHA256 = "f587488423d7c0abd0858ac6f1a2a0ea0482e85519eee774a90eb3feb6bd1e04"


def open_remote(url):
    context = ssl.create_default_context()
    # Some Python installations use an empty OpenSSL trust store on Debian/Ubuntu.
    system_ca = Path("/etc/ssl/certs/ca-certificates.crt")
    if not os.environ.get("SSL_CERT_FILE") and not context.get_ca_certs() and system_ca.is_file():
        context.load_verify_locations(cafile=str(system_ca))
    return urlopen(url, timeout=90, context=context)


def read_index(contents):
    if hashlib.sha256(contents).hexdigest() != INDEX_SHA256:
        raise ValueError("MAESTRO metadata checksum mismatch")
    return json.loads(contents)


def work_metadata(contents, sample):
    index = read_index(contents)
    matches = [key for key, path in index["midi_filename"].items() if Path(path).stem == sample]
    if len(matches) != 1:
        raise ValueError(f"Expected one MAESTRO metadata row for {sample}; found {len(matches)}")
    return {field: values[matches[0]] for field, values in index.items()}


def tree(directory):
    url = f"{HUB}/api/datasets/{REPO}/tree/{REVISION}/{quote(directory)}"
    with open_remote(url) as response:
        if 'rel="next"' in response.headers.get("Link", ""):
            raise ValueError(f"Unexpected pagination in a single-track directory: {directory}")
        return [entry for entry in json.load(response) if entry["type"] == "file"]


def select(entries, name):
    try:
        return next(entry for entry in entries if Path(entry["path"]).name == name)
    except StopIteration:
        raise ValueError(f"Missing required upstream file: {name}") from None


def sample_files(sample):
    score = tree(f"score/{sample}")
    perf = tree(f"mistake/{sample}")
    files = {
        "score.mid": select(score, "mix.mid"),
        "performance.mid": select(perf, "mix.mid"),
        "performance.wav": select(perf, "mix.wav"),
    }
    for name, role in LABELS.items():
        directory = f"label/{role}/{sample}/stems_midi"
        stems = [entry for entry in tree(directory) if entry["path"].lower().endswith(".mid")]
        if len(stems) != 1:
            raise ValueError(f"Expected a single piano MIDI stem in {directory}; found {len(stems)}")
        files[name] = stems[0]
    return files


def download(entry, output):
    url = f"{HUB}/datasets/{REPO}/resolve/{REVISION}/{quote(entry['path'])}"
    size = entry["size"]
    sha = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {size}\0".encode())
    with open_remote(url) as src, output.open("xb") as dst:
        while chunk := src.read(256 * 1024):
            dst.write(chunk)
            sha.update(chunk)
            git_blob.update(chunk)
        if dst.tell() != size:
            raise ValueError(f"Size mismatch for {entry['path']}")
    lfs = entry.get("lfs")
    computed, expected = (sha.hexdigest(), lfs["oid"]) if lfs else (git_blob.hexdigest(), entry["oid"])
    if computed != expected:
        raise ValueError(f"Upstream checksum mismatch for {entry['path']}")
    return {"path": entry["path"], "url": url, "size": size, "sha256": sha.hexdigest()}


def verify_cached(target):
    with (target / "provenance.json").open() as source:
        record = json.load(source)
    if (record["repository"], record["revision"], record["sample_id"]) != (REPO, REVISION, target.name):
        raise ValueError(f"Cache identity mismatch: {target}")
    if set(record["files"]) != FILES:
        raise ValueError(f"Incomplete sample manifest: {target}")
    for name, meta in record["files"].items():
        path = target / name
        sha = hashlib.sha256()
        with path.open("rb") as src:
            while chunk := src.read(256 * 1024):
                sha.update(chunk)
        if path.stat().st_size != meta["size"] or sha.hexdigest() != meta["sha256"]:
            raise ValueError(f"Cached file has changed: {path}")


def fetch_sample(sample, root=ROOT, index_contents=None):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", sample):
        raise ValueError("Provide one MAESTRO-E sample folder name.")
    target = root / sample
    if target.exists():
        verify_cached(target)
        return target
    if index_contents is None:
        with open_remote(INDEX_URL) as source:
            index_contents = source.read()
    work = work_metadata(index_contents, sample)
    files = sample_files(sample)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / sample
        stage.mkdir()
        metadata = {name: download(entry, stage / name) for name, entry in files.items()}
        record = {
            "repository": REPO, "revision": REVISION, "sample_id": sample,
            "maestro": work, "index_url": INDEX_URL, "files": metadata,
        }
        (stage / "provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            verify_cached(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_id", help="A single folder name from the official score/ directory")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(fetch_sample(args.sample_id, args.root))
