"""Run the trained joint detector on a local score and performance recording."""

import argparse
import base64
from bisect import bisect_left, bisect_right
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT / "experiments/outputs/maestro_e_models/joint.pt"
VERIFIER_CHECKPOINT = PROJECT / "experiments/outputs/maestro_e_verifiers/joint.pt"
CONCORDANCE_CHECKPOINT = PROJECT / "experiments/outputs/maestro_e_concordance_models/joint.pt"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def section(text):
    try:
        start, stop = map(int, text.split("-"))
        if 1 <= start <= stop:
            return start, stop
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a measure range such as 1-15.")


def score_excerpt(base_notes, sections, end_beat=None):
    from src.score import unroll
    if end_beat is not None:
        if not sections:
            raise ValueError("--end-beat requires an explicit --section.")
        if not np.isfinite(end_beat) or end_beat < 1:
            raise ValueError("--end-beat must be finite and at least 1.")
    notes = unroll(base_notes, sections) if sections else base_notes
    if end_beat is None:
        return notes
    final_pass = f"{len(sections) - 1}."
    final_bar = sections[-1][1]
    notes = [note for note in notes if not note.id.startswith(final_pass)
             or note.measure != final_bar or note.beat <= end_beat]
    if not notes:
        raise ValueError("The selected score excerpt contains no note onsets.")
    return notes


def pick_edit(notes, aligned, played, score, duration):
    from experiments.maestro_e_features import HOP_SECONDS, LOW_PITCH
    for note, (pitch, time) in zip(notes, aligned):
        if not (1 <= time < duration - .3 and LOW_PITCH <= pitch < LOW_PITCH + score.shape[1]):
            continue
        nearby_score = (aligned[:, 0] == pitch) & (np.abs(aligned[:, 1] - time) <= .15)
        nearby_played = [e for e in played if e.pitch == pitch and abs(e.onset - time) <= .05]
        if nearby_score.sum() == 1 and len(nearby_played) == 1:
            frame = int(np.floor(time / HOP_SECONDS + .5))
            assert score[frame, int(pitch) - LOW_PITCH] == 1
            return dict(id=note.id, pitch=int(pitch), frame=frame, seconds=frame * HOP_SECONDS,
                        transcription_seconds=nearby_played[0].onset, measure=note.measure, beat=note.beat)
    raise ValueError("No isolated score note matches the transcription within 50 ms for a controlled edit.")


def notation_view(path, base_notes, notes, aligned, repeated, measures=None):
    from src.score import ScoreRenderer, source_id
    renderer = ScoreRenderer(path, measures=measures)
    links = renderer.link(base_notes)
    anchors = [
        {"id": n.id, "vid": links.get(source_id(n.id)), "pitch": n.pitch, "t": float(time),
         "bar": n.measure, "pass": int(n.id.split(".", 1)[0]) if repeated else 0}
        for n, (_, time) in zip(notes, aligned)
    ]
    return "".join(renderer.svg_pages()), sorted(anchors, key=lambda a: a["t"])


def score_positions(events, anchors, removed_id):
    """A missing alert can name a note. An extra alert can only point to a nearby beat."""
    times = [a["t"] for a in anchors]
    locations = []
    for kind, pitch, t, _ in events:
        i = min(bisect_left(times, t), len(anchors) - 1)
        nearest = min(anchors[max(0, i-1):i+1], key=lambda a: abs(a["t"] - t))
        interval = .05 if kind == "missing" else .20
        window = anchors[bisect_left(times, t-interval):bisect_right(times, t+interval)]
        candidates = [a for a in window if a["vid"] and
                      (kind == "extra" or (a["pitch"] == pitch and a["id"] != removed_id))]
        hit = min(candidates, key=lambda a: abs(a["t"] - t), default=None)
        locations.append([hit["pass"], hit["bar"], hit["vid"]] if hit else [nearest["pass"], None, None])
    return locations


def prepare(args):
    from experiments.maestro_e_features import HOP_SECONDS, aligned_score_events, audio_features, note_array, onset_grid
    from src.events import load_midi
    from src.score import is_score_file, load_reference

    base_notes = load_reference(args.score)
    end_beat = getattr(args, "end_beat", None)
    notes = score_excerpt(base_notes, args.section, end_beat)
    args.bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as folder:
        temp = Path(folder)
        wav = temp / "recording.wav"
        decoder = [str(args.ffmpeg), "-nostdin", "-v", "error", "-i", str(args.audio), "-map", "0:a:0"]
        # Preserve source rate and channel count. audio_features applies the same resampling as training.
        subprocess.run([*decoder, "-c:a", "pcm_s24le", str(wav)], check=True)
        preview = temp / "playback.mp3"
        subprocess.run([str(args.ffmpeg), "-nostdin", "-v", "error", "-i", str(wav), "-ac", "1",
                        "-c:a", "libmp3lame", "-b:a", "64k", str(preview)], check=True)
        transcription = args.transcription
        if transcription is None:
            source = args.audio if getattr(args, "transcribe_source", False) else wav
            subprocess.run([str(args.gpu_python), "-m", "experiments.maestro_e_transcribe",
                            "--audio", str(source.resolve()), "--output-root", str(temp.resolve()),
                            "--ffmpeg", str(args.ffmpeg)], check=True)
            transcription = temp / "transkun.mid"
        played = load_midi(transcription, annotate=False)
        audio, duration = audio_features(wav)
        extra_inputs = {}
        if args.verifier_inputs or args.pair_inputs:
            from src.compare import compare
            comparison = compare(notes, played)
            if args.verifier_inputs:
                from experiments.maestro_e_verifier_features import candidate_inputs
                raw = candidate_inputs(notes, played, audio, duration, comparison)
                extra_inputs.update({f"candidate_{key}": value for key, value in raw.items()})
            if args.pair_inputs:
                from experiments.maestro_e_pair_features import pair_inputs
                raw = pair_inputs(notes, played, audio, duration, comparison=comparison)
                extra_inputs.update({f"pair_{key}": value for key, value in raw.items()})
                from experiments.note_sequence import windows
                extra_inputs["sequence"], extra_inputs["sequence_links"] = windows(comparison)
                guide_times = comparison.time_map(np.array([[n.onset, n.offset] for n in notes]).ravel()).reshape(-1, 2)
                extra_inputs["roll_guide"] = np.column_stack(([n.pitch for n in notes], guide_times))
                extra_inputs["roll_played"] = np.asarray([[n.pitch, n.onset, n.offset] for n in played]).reshape(-1, 3)
                by_id = {n.id: n for n in notes}
                positions = [{"bar": by_id[r].measure, "beat": by_id[r].beat,
                              "pass": int(r.split(".", 1)[0]) if args.section else 0} for r in raw["ref_id"]]
                extra_inputs["positions"] = json.dumps(positions)
            aligned = note_array(notes)
            aligned[:, 1] = comparison.time_map(aligned[:, 1])
        else:
            aligned = aligned_score_events(notes, played)
        score, _ = onset_grid(aligned, len(audio), duration)
        edit = pick_edit(notes, aligned, played, score, duration) if args.compare_edit else None
        svg, anchors = "", []
        if is_score_file(args.score) and not args.no_score_view:
            measures = args.section[0] if args.section and len(args.section) == 1 else None
            svg, anchors = notation_view(args.score, base_notes, notes, aligned, bool(args.section), measures)
            if edit:
                anchor = next(a for a in anchors if a["id"] == edit["id"])
                edit.update(vid=anchor["vid"], pass_index=anchor["pass"])
        metadata = {
            "audio": args.audio.name, "score": args.score.name, "audio_sha256": digest(args.audio),
            "score_sha256": digest(args.score), "transcription_sha256": digest(transcription),
            "transcription": "provided" if args.transcription else "inferred",
            "sections": args.section, "duration": duration, "hop_seconds": HOP_SECONDS, "edit": edit,
        }
        if end_beat is not None:
            metadata["end_beat"] = end_beat
        staged = temp / "input.npz"
        np.savez_compressed(staged, audio=audio, score=score, metadata=json.dumps(metadata),
                            playback=np.frombuffer(preview.read_bytes(), dtype=np.uint8),
                            svg=svg, anchors=json.dumps(anchors), **extra_inputs)
        os.replace(staged, args.bundle)
    print(f"{args.bundle}: {len(notes)} score notes, {len(played)} transcribed notes, {duration:.2f} s")


def playback_inputs(data):
    meta = json.loads(data["metadata"].item())
    playback = base64.b64encode(data["playback"].tobytes()).decode("ascii")
    svg = data["svg"].item() if "svg" in data else ""
    anchors = json.loads(data["anchors"].item()) if "anchors" in data else []
    return meta, playback, svg, anchors


def predict(args):
    import torch
    from experiments.maestro_e_train import ErrorDetector, HOP, KINDS, peak_candidates

    if not torch.cuda.is_available():
        raise RuntimeError("This demo requires a CUDA device.")
    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    if checkpoint["mode"] != "joint" or not np.isclose(checkpoint["hop_seconds"], HOP):
        raise ValueError("Select a joint detector checkpoint trained on the same 20 ms grid.")
    model = ErrorDetector().to("cuda")
    model.load_state_dict(checkpoint["state_dict"])
    with np.load(args.bundle, allow_pickle=False) as data:
        audio, score = data["audio"], data["score"]
        meta, playback, svg, anchors = playback_inputs(data)
    if not np.isclose(meta["hop_seconds"], HOP) or audio.shape != score.shape or audio.shape[1] != 88:
        raise ValueError("Demo features do not match the checkpoint input layout.")
    meta.update(checkpoint_sha256=digest(args.checkpoint), thresholds=dict(zip(KINDS, checkpoint["thresholds"])))
    scores = {"original": score}
    edit = meta["edit"]
    if edit:
        revised = score.copy()
        revised[edit["frame"], edit["pitch"] - 21] = 0
        if np.count_nonzero(score != revised) != 1:
            raise ValueError("The edit must remove exactly one score onset.")
        scores["edited"] = revised
    results, locations = {}, {}
    for name, roll in scores.items():
        inputs = torch.from_numpy(np.stack([audio, roll]).astype(np.float32))
        probabilities = peak_candidates(model, {name: (inputs, None, None)}, "cuda")[name]
        events = []
        for kind, peaks, threshold in zip(KINDS, probabilities, checkpoint["thresholds"]):
            events.extend([kind, pitch, round(t, 3), round(p, 5)] for p, pitch, t in peaks if p >= threshold)
        results[name] = sorted(events, key=lambda event: (event[2], event[1], event[0]))
        if anchors:
            removed_id = edit["id"] if name == "edited" else None
            locations[name] = score_positions(results[name], anchors, removed_id)
    write_report(args.out, meta, results, locations, playback, svg)


def verify(args):
    import torch
    from experiments.maestro_e_verifier_eval import KINDS

    if not torch.cuda.is_available():
        raise RuntimeError("The candidate verifier requires a CUDA device.")
    with np.load(args.bundle, allow_pickle=False) as data:
        if "candidate_meta" not in data:
            raise ValueError("Build this bundle with prepare --verifier-inputs.")
        candidates = {key.removeprefix("candidate_"): data[key] for key in data.files if key.startswith("candidate_")}
        meta, playback, svg, anchors = playback_inputs(data)
    if args.calibration:
        from experiments.maestro_e_concordance_train import load_model, predict as score_candidates

        path = args.checkpoint or CONCORDANCE_CHECKPOINT
        calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
        checksum = digest(path)
        if calibration['split'] != 'validation' or checksum != calibration['signature']['checkpoint_sha256']['joint']:
            raise ValueError("The joint checkpoint must match the independent validation calibration.")
        thresholds = calibration['thresholds']['joint']
        model = load_model(path)
        meta.update(architecture="pitch_centred_concordance", calibration_sha256=digest(args.calibration))
    else:
        from experiments.maestro_e_verifier_train import CandidateVerifier, predict as score_candidates

        path = args.checkpoint or VERIFIER_CHECKPOINT
        checksum = digest(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["mode"] != "joint" or "thresholds" not in checkpoint:
            raise ValueError("Select a joint candidate checkpoint, supplying --calibration for the concordance model.")
        if candidates["meta_names"].tolist() != checkpoint["meta_names"]:
            raise ValueError("Candidate metadata fields differ from the verifier checkpoint.")
        model = CandidateVerifier(len(checkpoint["meta_names"]), "joint").to("cuda")
        model.load_state_dict(checkpoint["state_dict"])
        thresholds = checkpoint["thresholds"]
    scores = score_candidates(model, {"recording": candidates})["recording"]
    events = [[KINDS[int(kind)], int(pitch), float(time), float(score)] for kind, pitch, time, score in
              zip(candidates["kind"], candidates["pitch"], candidates["time"], scores, strict=True)]
    events.sort(key=lambda event: (event[2], event[1], event[0]))
    results = {"dtw": events, "retained": [event for event in events if event[3] >= thresholds[event[0]]]}
    locations = {key: score_positions(values, anchors, None) for key, values in results.items()} if anchors else {}
    meta.pop("edit", None)
    meta.update(checkpoint_sha256=checksum, thresholds=thresholds, model="joint_candidate_verifier")
    write_report(args.out, meta, results, locations, playback, svg)


def write_report(out, meta, results, locations, playback, svg):
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"metadata": meta, "events": results, "locations": locations}, ensure_ascii=False,
                         allow_nan=False).replace("<", "\\u003c")
    html = HTML.replace("%%PLAYBACK%%", playback).replace("%%NOTATION%%", svg).replace("%%DATA%%", payload)
    out.write_text(html, encoding="utf-8")
    print(out, {k: len(v) for k, v in results.items()}, flush=True)


HTML = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>피아노 연주 · 악보 비교</title>
<style>
body{max-width:54rem;margin:2.5rem auto;padding:0 1.2rem;color:#182636;background:#faf9f6;font:16px/1.6 system-ui,sans-serif}
h1{font-size:1.9rem}h2{font-size:1.2rem;margin-top:2rem}audio{width:100%}select,button{font:inherit}
button{cursor:pointer;color:#034c60}table{border-collapse:collapse;width:100%}th,td{padding:.35rem .5rem;text-align:left;border-bottom:1px solid #cfd7d9}
details{margin-top:1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}.scroll{max-height:24rem;overflow:auto}
#music{max-height:27rem;overflow:auto;background:white;border:1px solid #cfd7d9}
#music svg{width:100%;height:auto;display:block}
#music .flag-missing,#music .flag-missing *{fill:#b84023;stroke:#b84023}
#music .flag-extra,#music .flag-extra *{fill:#08758a;stroke:#08758a}
#music .flag-missing.flag-extra,#music .flag-missing.flag-extra *{fill:#7833a5;stroke:#7833a5}
#music .removed{outline:2px dashed #8d5600;outline-offset:3px}
#music .selected{outline:3px solid #293348;outline-offset:5px}#music .flag-missing,#music .flag-extra,#music .removed{cursor:pointer}
.miss{color:#b84023}.extra{color:#08758a}.mixed{color:#7833a5}label{display:inline-block;margin:0 .6rem .5rem 0}[hidden]{display:none!important}
</style><main><h1>피아노 연주와 악보 비교</h1><p id="source"></p>
<audio id="player" controls preload="metadata" src="data:audio/mpeg;base64,%%PLAYBACK%%"></audio>
<section id="edit"></section><h2 id="eventsTitle">모델이 표시한 음</h2><p id="verifierSummary" hidden></p>
<label><span id="variantLabel">악보</span> <select id="variant"></select></label>
<label>유형 <select id="kind"><option value="">전체</option><option value="missing">누락음</option><option value="extra">추가음</option></select></label>
<label id="passLabel" hidden>연주 구간 <select id="pass"></select></label>
<section id="notation" hidden><p><b class="miss">주황</b>은 50ms 이내 같은 높이의 누락음 후보,
<b class="extra">청록</b>은 추가음 근처의 악보 위치(최대 200ms),
<b class="mixed">보라</b>는 두 표시가 겹친 위치입니다. 추가음 자체는 악보에 없어요.
악보 음표나 아래 시각을 누르면 해당 연주 구간을 들을 수 있습니다.</p>
<div id="music" aria-label="악보 위 모델 예측">%%NOTATION%%</div><p id="editMark"></p></section>
<p id="count"></p><div class="scroll"><table><thead><tr><th>연주 시각</th><th>유형</th><th>음</th><th id="barHead" hidden>악보 위치</th><th>모델 점수</th></tr></thead><tbody id="rows"></tbody></table></div>
<details><summary>입력 파일과 모델 정보</summary><pre id="meta"></pre></details></main>
<script id="result" type="application/json">%%DATA%%</script>
<script>
const data=JSON.parse(document.getElementById('result').textContent), m=data.metadata, ev=data.events,loc=data.locations;
const $=id=>document.getElementById(id), names={missing:'누락음',extra:'추가음',original:'원래 악보',edited:'편집한 악보',dtw:'검증 전 · 전체 후보',retained:'검증 후 · 남은 후보'};
const note=p=>['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'][p%12]+(Math.floor(p/12)-1);
function jump(t){const player=$('player');player.currentTime=Math.max(0,t-0.45);player.play().catch(()=>{});}
function add(parent,tag,value){const el=document.createElement(tag);el.textContent=value;parent.append(el);return el;}
const engraved=new Map([...$('music').querySelectorAll('g.note[id]')].map(el=>[el.id,el])), hasScore=engraved.size>0;
const repeats=hasScore&&m.sections&&m.sections.length>1;
if(hasScore){$('notation').hidden=false;$('barHead').hidden=false;}
if(repeats){$('passLabel').hidden=false;m.sections.forEach(([start,end],i)=>add($('pass'),'option',(i+1)+'번째 · '+start+'–'+end+'마디').value=i);}
let active=new Map();
function focusNote(vid){const old=$('music').querySelector('.selected');if(old)old.classList.remove('selected');
const el=engraved.get(vid);if(!el)return;el.classList.add('selected');const host=$('music');
host.scrollTo({top:host.scrollTop+el.getBoundingClientRect().top-host.getBoundingClientRect().top-host.clientHeight/2,behavior:'smooth'});}
$('music').addEventListener('click',e=>{const el=e.target.closest('g.note');if(!el)return;
const hits=active.get(el.id)||[];if(hits.length){const t=$('player').currentTime;
const best=hits.reduce((a,b)=>Math.abs(a-t)<=Math.abs(b-t)?a:b);jump(best);focusNote(el.id);}
else if(el.classList.contains('removed')){jump(m.edit.seconds);focusNote(el.id);}});
$('source').textContent=m.audio+' · '+m.score+' · '+m.duration.toFixed(1)+'초';
for(const key of Object.keys(ev))add($('variant'),'option',names[key]).value=key;
const verifier=m.model==='joint_candidate_verifier';
if(verifier){document.title='연주 오류 후보 재검증';$('eventsTitle').textContent='악보와 연주를 대조한 오류 후보';
$('variantLabel').textContent='표시할 후보';$('variant').value='retained';
const summary=$('verifierSummary');summary.hidden=false;
const counts=['missing','extra'].map(k=>names[k]+' '+ev.dtw.filter(e=>e[0]===k).length+'개 → '+ev.retained.filter(e=>e[0]===k).length+'개');
summary.textContent=counts.join(' · ')+'. 검증 전에는 전사와 악보를 시간 정렬해 찾은 후보를 모두 표시합니다. 두 목록의 점수가 높을수록 결합 모델이 해당 후보를 실제 오류로 볼 가능성이 큽니다. 검증 후에는 누락음 '+m.thresholds.missing.toFixed(2)+', 추가음 '+m.thresholds.extra.toFixed(2)+' 이상인 후보를 표시합니다. 다른 음으로 바꿔 친 곳은 누락음과 추가음이 한 쌍으로 나타날 수 있습니다.';}
if(m.edit){const x=m.edit,p=$('edit');add(p,'h2','악보 한 음 제거 실험');
const location=x.measure==null?'':x.measure+'마디 · ';
add(p,'p',location+note(x.pitch)+' 한 음을 펼친 악보 입력에서 제거했습니다. 원음과 시간 정렬은 두 조건에서 같습니다. 이 위치는 악보와 전사 결과가 일치한 음 중에서 모델 예측을 보기 전에 골랐습니다.');
const button=add(p,'button',x.seconds.toFixed(2)+'초 듣기');button.onclick=()=>jump(x.seconds);
for(const [variant,events] of Object.entries(ev)){const local=events.filter(([k,p,t])=>k==='extra'&&p===x.pitch&&Math.abs(t-x.transcription_seconds)<=0.0500001);
const peak=local.length?'있음 (점수 '+Math.max(...local.map(e=>e[3])).toFixed(3)+')':'없음';
const extras=events.filter(e=>e[0]==='extra').length;
add(p,'p',names[variant]+' · 이 음의 추가음 예측 '+peak+' · 전곡 추가음 예측 '+extras+'개');}}
function render(){const variant=$('variant').value,pass=Number($('pass').value),events=ev[variant];
const positions=loc[variant]||[];active=new Map();let shown=0,mapped=0;
for(const n of engraved.values())n.classList.remove('flag-missing','flag-extra','removed','selected');
const editHere=m.edit&&variant==='edited'&&(!repeats||m.edit.pass_index===pass)&&engraved.get(m.edit.vid);
if(editHere)editHere.classList.add('removed');
$('editMark').textContent=editHere?'점선은 이번 연주 구간에서 입력을 제거한 원래 악보 음표입니다.':'';
$('rows').replaceChildren();events.forEach(([type,pitch,time,prob],i)=>{const [which,bar,vid]=positions[i]||[];
if((repeats&&which!==pass)||($('kind').value&&type!==$('kind').value))return;shown++;
const el=engraved.get(vid);if(el){mapped++;el.classList.add('flag-'+type);if(!active.has(vid))active.set(vid,[]);active.get(vid).push(time);}
const tr=add($('rows'),'tr',''),td=add(tr,'td',''),b=add(td,'button',time.toFixed(2)+'초');
b.onclick=()=>{jump(time);focusNote(vid);};add(tr,'td',names[type]);add(tr,'td',note(pitch));
if(hasScore)add(tr,'td',el?bar+'마디':'연결 없음');add(tr,'td',prob.toFixed(3));});
$('count').textContent='선택한 조건 '+shown+'개 / 전곡 '+(verifier?'후보 ':'모델 예측 ')+events.length+'개'+
(hasScore?' · 악보에 연결된 예측 '+mapped+'개':'')+' · 시각을 눌러 재생하세요.';}
$('variant').onchange=render;$('kind').onchange=render;$('pass').onchange=render;render();$('meta').textContent=JSON.stringify(m,null,2);
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Decode audio and build aligned model inputs in the project Python.")
    prep.add_argument("--audio", type=Path, required=True)
    prep.add_argument("--score", type=Path, required=True, help="MusicXML, compressed MusicXML, or reference MIDI.")
    transcription = prep.add_mutually_exclusive_group()
    transcription.add_argument("--transcription", type=Path, help="Existing MIDI transcribed from this exact recording.")
    transcription.add_argument("--transcribe-source", action="store_true", help="Run Transkun directly on the original recording.")
    prep.add_argument("--gpu-python", default=sys.executable, help="Python with CUDA and Transkun for new recordings.")
    prep.add_argument("--ffmpeg", default="ffmpeg")
    prep.add_argument("--section", type=section, action="append", help="Repeat in played order, e.g. --section 1-15.")
    prep.add_argument("--end-beat", type=float, help="Include onsets through this beat of the final section's last measure (1-based, in quarter notes).")
    prep.add_argument("--compare-edit", action="store_true", help="Compare an additional score with one onset removed.")
    prep.add_argument("--verifier-inputs", action="store_true", help="Include original-score DTW candidates and local score/audio windows.")
    prep.add_argument("--pair-inputs", action="store_true", help="Include expected and performed pitches for paired-substitution analysis.")
    prep.add_argument("--no-score-view", action="store_true", help="Omit the engraved MusicXML view.")
    prep.add_argument("--bundle", type=Path, required=True)
    pred = commands.add_parser("predict", help="Run the trained model on GPU and generate a standalone HTML report.")
    pred.add_argument("--bundle", type=Path, required=True)
    pred.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    pred.add_argument("--out", type=Path, required=True)
    verifier = commands.add_parser("verify", help="Filter original DTW candidates on GPU and compare them to the retained subset.")
    verifier.add_argument("--bundle", type=Path, required=True)
    verifier.add_argument("--checkpoint", type=Path, help="Override the selected joint model checkpoint.")
    verifier.add_argument("--calibration", type=Path, help="Select the pitch-centred concordance model and its frozen validation thresholds.")
    verifier.add_argument("--out", type=Path, required=True)
    from experiments.performance_pairs import add_pairs_command, render_pairs
    add_pairs_command(commands)
    args = parser.parse_args()
    {"prepare": prepare, "predict": predict, "verify": verify, "pairs": render_pairs}[args.command](args)


if __name__ == "__main__":
    main()
