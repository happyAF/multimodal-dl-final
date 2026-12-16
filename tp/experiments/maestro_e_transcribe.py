"""Transcribe MAESTRO-E performances with Transkun 2.0.1 on a CUDA device.

Select the GPU with CUDA_VISIBLE_DEVICES. The input root contains one directory
per sample ID and the CSV manifest uses a sample_id column.
"""

import argparse
import csv
import hashlib
import io
import json
import os
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile

import moduleconf
import numpy as np
import soxr
import torch
from pydub import AudioSegment
from transkun.Data import writeMidi


PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_atomic(path, payload):
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_audio(path):
    recording = AudioSegment.from_file(path)
    if recording.channels not in (1, 2):
        raise ValueError(f"Expected mono or stereo audio, got {recording.channels} channels: {path}")
    # The published Transkun CLI normalizes samples by 2**15. Convert 24-bit
    # MAESTRO-E recordings to signed 16-bit PCM before applying that scale.
    stereo = recording.set_sample_width(2).set_channels(2)
    samples = np.frombuffer(stereo.raw_data, dtype="<i2").reshape(-1, 2)
    return recording.frame_rate, samples.astype(np.float32) / 32768.0


def transcribe(model, audio_path, output_dir, settings):
    sample_rate, audio = load_audio(audio_path)
    duration = len(audio) / sample_rate
    if sample_rate != model.fs:
        audio = soxr.resample(audio, sample_rate, model.fs)
    with torch.no_grad():
        notes = model.transcribe(torch.from_numpy(np.ascontiguousarray(audio)).to("cuda"),
                                 stepInSecond=None, segmentSizeInSecond=None, discardSecondHalf=False)
    midi = io.BytesIO()
    writeMidi(notes).write(midi)
    payload = midi.getvalue()
    record = dict(settings, input=audio_path.name, input_sha256=sha256(audio_path),
                  input_rate=sample_rate, duration_seconds=duration,
                  piano_notes=sum(n.pitch > 0 for n in notes), midi_sha256=hashlib.sha256(payload).hexdigest())
    output_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(output_dir / "transkun.mid", payload)
    write_atomic(output_dir / "transkun.json", (json.dumps(record, indent=2) + "\n").encode())
    print(f"{output_dir.name}: {duration:.2f} s, {record['piano_notes']} notes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample-id", action="append", help="Repeat to transcribe several sample IDs.")
    group.add_argument("--manifest", type=Path, help="CSV with one row per performance.")
    group.add_argument("--audio", type=Path, help="Transcribe one local recording into --output-root.")
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data/maestro_e")
    parser.add_argument("--output-root", type=Path, default=PROJECT / "experiments/outputs/maestro_e_baseline")
    parser.add_argument("--ffmpeg", help="FFmpeg executable used by pydub for compressed recordings.")
    parser.add_argument("--audio-name", default="performance.wav", choices=["performance.wav", "performance.mp3"])
    args = parser.parse_args()
    if args.ffmpeg:
        AudioSegment.converter = args.ffmpeg
    sample_ids = args.sample_id
    if args.manifest:
        with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
            sample_ids = [row["sample_id"] for row in csv.DictReader(stream)]
    if args.audio:
        if not args.audio.is_file():
            parser.error(f"Missing audio file: {args.audio}")
        sample_ids = []
    elif not sample_ids or len(set(sample_ids)) != len(sample_ids):
        parser.error("Provide one or more distinct sample IDs.")
    for sample_id in sample_ids:
        if not sample_id or sample_id in {".", ".."} or Path(sample_id).name != sample_id:
            parser.error(f"Invalid sample ID: {sample_id!r}")
        if not (args.data_root / sample_id / args.audio_name).is_file():
            parser.error(f"Missing {args.audio_name} for {sample_id}")
    if version("transkun") != "2.0.1" or not torch.cuda.is_available():
        parser.error("This baseline requires transkun==2.0.1 and an available CUDA device.")

    assets = files("transkun").joinpath("pretrained")
    config_path, weights_path = Path(str(assets / "2.0.conf")), Path(str(assets / "2.0.pt"))
    config = moduleconf.parseFromFile(str(config_path))["Model"]
    model = config.module.TransKun(conf=config.config).to("cuda")
    weights = torch.load(weights_path, map_location="cuda", weights_only=False)
    state_key = "best_state_dict" if "best_state_dict" in weights else "state_dict"
    model.load_state_dict(weights[state_key], strict=False)
    del weights
    model.eval()
    settings = dict(transkun=version("transkun"), torch=torch.__version__, cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    checkpoint_sha256=sha256(weights_path), config_sha256=sha256(config_path),
                    sample_rate=model.fs, segment_seconds=model.segmentSizeInSecond,
                    hop_seconds=model.segmentHopSizeInSecond, discard_second_half=False)
    if args.audio:
        transcribe(model, args.audio, args.output_root, settings)
        return
    print(f"Transkun {settings['transkun']}, {settings['device']}, {len(sample_ids)} performance(s)", flush=True)
    for sample_id in sample_ids:
        transcribe(model, args.data_root / sample_id / args.audio_name, args.output_root / sample_id, settings)


if __name__ == "__main__":
    main()
