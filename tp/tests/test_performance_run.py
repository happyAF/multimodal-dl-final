import os
from pathlib import Path
import subprocess
import sys

import pytest

from experiments import performance_run


def argument(command, option):
    return command[command.index(option) + 1]


@pytest.fixture
def demo(tmp_path, monkeypatch):
    audio = tmp_path / "쇼팽 연주.mp3"
    score = tmp_path / "쇼팽 악보.mxl"
    audio.write_bytes(b"audio")
    score.write_bytes(b"score")
    out = tmp_path / "연주 결과.html"
    out.write_text("previous report", encoding="utf-8")
    decoder = tmp_path / "ffmpeg"
    gpu_python = tmp_path / "gpu-python"
    for executable in (decoder, tmp_path / "ffprobe", gpu_python):
        executable.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
        executable.chmod(0o755)
    for name, suffix in (("CHECKPOINT", "maestro_e_pair_contrast_models/joint.pt"),
                         ("CALIBRATION", "maestro_e_pair_contrast/calibration.json")):
        asset = tmp_path / suffix
        asset.parent.mkdir()
        asset.touch()
        monkeypatch.setattr(performance_run, name, asset)
    monkeypatch.setattr(performance_run, "PREP_PYTHON", Path(sys.executable))
    options = ["--audio", str(audio), "--score", str(score), "--out", str(out),
               "--ffmpeg", str(decoder), "--gpu-python", str(gpu_python),
               "--section", "1-4", "--section", "2-3", "--end-beat", "2.5",
               "--gpu", "3"]
    calls = []

    def simulate(fail_at=None):
        def run(command, **kwargs):
            command = [str(part) for part in command]
            stage = next((name for name in ("prepare", "pairs") if name in command), None)
            if stage:
                env = kwargs.get("env", os.environ)
                calls.append((stage, command, env.get("CUDA_VISIBLE_DEVICES")))
                if stage == "prepare":
                    path = Path(argument(command, "--bundle"))
                    path.write_bytes(b"prepared input")
                else:
                    bundle = Path(argument(command, "--bundle"))
                    assert bundle.read_bytes() == b"prepared input"
                    staged = Path(argument(command, "--out"))
                    assert staged != out
                    staged.write_text("new report", encoding="utf-8")
                    assert out.read_text(encoding="utf-8") == "previous report"
                if stage == fail_at:
                    if kwargs.get("check"):
                        raise subprocess.CalledProcessError(1, command)
                    return subprocess.CompletedProcess(command, 1)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        monkeypatch.setattr(subprocess, "run", run)

    return options, out, calls, simulate


def test_run_forwards_score_excerpt_and_publishes_selected_model(demo):
    options, out, calls, simulate = demo
    simulate()
    performance_run.main(options)

    assert [(stage, gpu) for stage, _, gpu in calls] == [("prepare", "3"), ("pairs", "3")]
    prepare, pairs = [command for _, command, _ in calls]
    for flag in ("--audio", "--score", "--gpu-python", "--ffmpeg"):
        assert Path(argument(prepare, flag)) == Path(argument(options, flag))
    assert "--pair-inputs" in prepare and "--transcribe-source" in prepare
    assert "--transcription" not in prepare
    assert [prepare[i + 1] for i, value in enumerate(prepare) if value == "--section"] == ["1-4", "2-3"]
    assert float(argument(prepare, "--end-beat")) == 2.5
    assert Path(pairs[0]).samefile(argument(options, "--gpu-python"))
    assert Path(argument(pairs, "--checkpoint")).parts[-2:] == ("maestro_e_pair_contrast_models", "joint.pt")
    assert Path(argument(pairs, "--calibration")).parts[-2:] == ("maestro_e_pair_contrast", "calibration.json")
    assert out.read_text(encoding="utf-8") == "new report"


@pytest.mark.parametrize("failed_stage", ["prepare", "pairs"])
def test_failed_stage_leaves_existing_report_usable(demo, failed_stage):
    options, out, calls, simulate = demo
    simulate(fail_at=failed_stage)
    with pytest.raises((subprocess.CalledProcessError, SystemExit)):
        performance_run.main(options)
    assert calls[-1][0] == failed_stage
    assert out.read_text(encoding="utf-8") == "previous report"


def test_whole_score_preserves_caller_gpu_visibility(demo, monkeypatch):
    options, _, calls, simulate = demo
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    simulate()
    performance_run.main(options[:options.index("--section")])
    prepare = calls[0][1]
    assert "--section" not in prepare and "--end-beat" not in prepare
    assert [gpu for _, _, gpu in calls] == ["2,5", "2,5"]
