# 실행과 재현

완성된 [쇼팽 데모](reports/chopin_note_transformer.html)는 브라우저에서 바로 열 수 있습니다. 아래 명령의 작업 디렉터리는 이 README가 있는 tp입니다.

## 환경

Python 3.11을 사용합니다. 전처리 환경은 uv sync --locked 로 설치합니다. 학습·추론용 .venv-gpu 환경에는 PyTorch, NumPy, SciPy, scikit-learn이 필요합니다. 신규 녹음 전사에는 CUDA, Transkun 및 FFmpeg와 ffprobe도 필요합니다. [사용한 전사 환경](experiments/results/maestro_e_pilot/README.md)을 참고하세요.

## 시퀀스 모델 학습과 평가

기준 악보 MIDI, 전사 MIDI, 정답 기록과 후보 특징을 포함했습니다. 다음 명령으로 음표 시퀀스를 다시 추출하고 평균 풀링과 셀프어텐션을 동일 조건에서 학습할 수 있습니다.

```bash
.venv/bin/python -m experiments.note_sequence
.venv-gpu/bin/python -m experiments.note_transformer
```

## 쇼팽 데모 재생성

기존 쇼팽 전사 MIDI를 사용하면 전사 단계를 다시 실행할 필요가 없습니다.

```bash
.venv/bin/python -m experiments.performance_demo prepare --audio data/recordings/audio/즉흥환상곡.mp3 --score data/scores/fantaisie_impromptu.mxl --section 1-40 --end-beat 3.5 --transcription experiments/outputs/performance_demo/chopin_recording/transkun.mid --pair-inputs --bundle /tmp/chopin-pairs.npz
.venv-gpu/bin/python -m experiments.performance_demo pairs --bundle /tmp/chopin-pairs.npz --checkpoint experiments/outputs/maestro_e_pair_contrast_models/joint.pt --calibration experiments/results/maestro_e_pair_contrast/calibration.json --sequence-checkpoint experiments/outputs/note_sequence_models/attention.pt --out reports/chopin_note_transformer.html
```

예전 실험 기록의 전체 공개 음원이나 중간 HTML을 다시 만들려면 각 실험 안내의 데이터 준비 절차를 따르세요.
