"""Generate a standalone, score-linked piano performance report from a recording."""

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
PREP_PYTHON = PROJECT / ".venv/bin/python"
GPU_PYTHON = PROJECT / ".venv-gpu/bin/python"
CHECKPOINT = PROJECT / "experiments/outputs/maestro_e_pair_contrast_models/joint.pt"
CALIBRATION = PROJECT / "experiments/results/maestro_e_pair_contrast/calibration.json"


def run(args):
    audio, score = args.audio.resolve(), args.score.resolve()
    output = args.out.absolute()
    if output.suffix.lower() not in (".html", ".htm") or output.resolve() in (audio, score):
        raise ValueError("Choose an HTML output path separate from the inputs.")
    if args.end_beat is not None and (not args.section or not math.isfinite(args.end_beat) or args.end_beat < 1):
        raise ValueError("--end-beat requires an explicit --section and a finite beat of at least 1.")
    if args.gpu is not None and args.gpu < 0:
        raise ValueError("--gpu must be a non-negative GPU index.")
    for path in (audio, score, CHECKPOINT, CALIBRATION):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}")

    env = os.environ.copy()
    # Some Conda installations expose only condabin, and the prep interpreter
    # links against shared libraries from the base installation.
    if env.get("CONDA_EXE"):
        conda = Path(env["CONDA_EXE"]).resolve().parent.parent
        if conda in PREP_PYTHON.resolve().parents:
            env["PATH"] = env.get("PATH", "") + os.pathsep + str(conda / "bin")
            libs = [str(conda / "lib"), env.get("LD_LIBRARY_PATH", "")]
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, libs))
    ffmpeg = shutil.which(args.ffmpeg, path=env.get("PATH"))
    gpu_python = shutil.which(str(args.gpu_python), path=env.get("PATH"))
    if not ffmpeg or not gpu_python or not os.access(PREP_PYTHON, os.X_OK):
        raise FileNotFoundError("Check FFmpeg, the project .venv, and --gpu-python (.venv-gpu/bin/python by default).")
    # Transkun's audio decoder locates ffprobe through PATH.
    ffmpeg = os.path.abspath(ffmpeg)
    env["PATH"] = str(Path(ffmpeg).parent) + os.pathsep + env.get("PATH", "")
    if not shutil.which("ffprobe", path=env["PATH"]):
        raise FileNotFoundError("Install ffprobe beside FFmpeg or put it on PATH.")
    # Keep the venv executable path: resolving its symlink bypasses the venv.
    gpu_python = os.path.abspath(gpu_python)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".piano-report-", dir=output.parent) as directory:
        bundle = Path(directory) / "pairs.npz"
        staged = Path(directory) / output.name
        prepare = [str(PREP_PYTHON), "-m", "experiments.performance_demo", "prepare",
                   "--audio", str(audio), "--score", str(score), "--pair-inputs", "--transcribe-source",
                   "--ffmpeg", ffmpeg, "--gpu-python", gpu_python, "--bundle", str(bundle)]
        for section in args.section or []:
            prepare.extend(["--section", section])
        if args.end_beat is not None:
            prepare.extend(["--end-beat", str(args.end_beat)])
        print("GPU 전사 및 악보 정렬", flush=True)
        subprocess.run(prepare, cwd=PROJECT, env=env, check=True)
        print("GPU 결합 모델 추론 및 리포트 생성", flush=True)
        sequence_args = []
        sequence_checkpoint = PROJECT / "experiments/outputs/note_sequence_models/attention.pt"
        if sequence_checkpoint.is_file():
            sequence_args = ["--sequence-checkpoint", str(sequence_checkpoint)]
        subprocess.run([gpu_python, "-m", "experiments.performance_demo", "pairs", *sequence_args,
                        "--bundle", str(bundle), "--checkpoint", str(CHECKPOINT),
                        "--calibration", str(CALIBRATION), "--out", str(staged)],
                       cwd=PROJECT, env=env, check=True)
        staged.replace(output)
    print(output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, help="Performance recording (e.g. MP3 or WAV).")
    parser.add_argument("--score", type=Path, required=True, help="Reference MXL, MusicXML or MIDI.")
    parser.add_argument("--out", type=Path, required=True, help="Destination HTML file.")
    parser.add_argument("--section", action="append", metavar="START-END", help="Inclusive bar range. Repeat in played order.")
    parser.add_argument("--end-beat", type=float, help="Last included onset in the final bar, in 1-based quarter notes.")
    parser.add_argument("--gpu", type=int, help="Set CUDA_VISIBLE_DEVICES to this index; otherwise inherit it.")
    parser.add_argument("--gpu-python", default=GPU_PYTHON, help="Python executable with Transkun and CUDA PyTorch.")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable.")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
