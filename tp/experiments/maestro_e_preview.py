"""Render a playable excerpt of a matched MAESTRO-E sample and its published labels."""

import argparse
import base64
import html
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf

from src.events import load_midi


def embedded(buffer, media_type):
    return f"data:{media_type};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def preview(sample, output, start=None, seconds=8.0):
    notes = {key: load_midi(sample / f"{key}.mid", annotate=False)
             for key in ("score", "performance", "missing", "extra")}
    labels = sorted(((n.onset, kind, n) for kind in ("missing", "extra") for n in notes[kind]),
                    key=lambda item: (item[0], item[1], item[2].pitch))
    if start is None:
        start = max(0, labels[0][0] - 2) if labels else 0
    with sf.SoundFile(sample / "performance.wav") as source:
        if not (0 <= start < len(source) / source.samplerate and seconds > 0):
            raise ValueError("Select a positive interval within the performance audio.")
        first = round(start * source.samplerate)
        source.seek(first)
        audio = source.read(max(1, round(seconds * source.samplerate)), dtype="float32")
        start = first / source.samplerate
        end = start + len(audio) / source.samplerate
        audio_file = io.BytesIO()
        sf.write(audio_file, audio, source.samplerate, format="WAV", subtype="PCM_16")

    fig, axes = plt.subplots(2, figsize=(10, 5), sharey=True, layout="constrained")
    for ax, key, axis_label in zip(axes, ("score", "performance"),
                                   ("Reference score time (s)", "Performance / label time (s)")):
        for note in notes[key]:
            if note.offset > start and note.onset < end:
                ax.plot([note.onset, note.offset], [note.pitch, note.pitch],
                        color="#344a59", linewidth=2)
        ax.set(xlabel=axis_label, ylabel="MIDI pitch", xlim=(start, end))
        ax.grid(alpha=0.2)
    for kind, marker, color in (("missing", "x", "#bf4c38"), ("extra", "+", "#007b76")):
        visible = [n for t, k, n in labels if k == kind and start <= t < end]
        axes[1].scatter([n.onset for n in visible], [n.pitch for n in visible],
                        label=kind, marker=marker, color=color, s=64, zorder=3)
    axes[1].legend(loc="upper right")
    figure = io.BytesIO()
    fig.savefig(figure, format="png", dpi=135)
    plt.close(fig)

    rows = "".join(f"<tr><td>{t:.3f}</td><td>{n.name}</td><td>{'누락음' if k == 'missing' else '추가음'}</td></tr>"
                   for t, k, n in labels if start <= t < end)
    if not rows:
        rows = '<tr><td colspan="3">이 구간에 등록된 오류가 없습니다.</td></tr>'
    metadata = json.loads((sample / "provenance.json").read_text())
    sample_id = html.escape(sample.name)
    source_url = f"https://huggingface.co/datasets/{metadata['repository']}/tree/{metadata['revision']}"
    page = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>악보와 연주 대조</title>
<style>body{{max-width:920px;margin:32px auto;padding:0 18px;font:16px/1.6 system-ui,sans-serif;color:#263845}}
img,audio{{width:100%}}td,th{{padding:4px 16px;text-align:left}}small{{overflow-wrap:anywhere}}</style>
<h1>악보와 연주 대조</h1><p>연주 {start:.2f}–{end:.2f}초 · MAESTRO-E의 공개 정답</p>
<audio controls src="{embedded(audio_file, 'audio/wav')}"></audio>
<img src="{embedded(figure, 'image/png')}" alt="기준 악보와 연주 MIDI의 음높이, 연주 시간축의 누락음과 추가음">
<p>위 그림은 기준 악보의 시간, 아래 그림은 재생 중인 연주의 시간입니다.
아래 선은 데이터셋이 제공한 연주 MIDI이며, 색 표시와 표는 저자가 주입한 오류의 정답입니다.</p>
<table><thead><tr><th>곡 시작부터 (초)</th><th>음높이</th><th>정답</th></tr></thead><tbody>{rows}</tbody></table>
<p><small><a href="{html.escape(source_url, quote=True)}">MAESTRO-E 원본</a> · {sample_id}</small></p></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", type=float)
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()
    print(preview(args.sample, args.out, args.start, args.seconds))
