# 악보와 연주를 함께 학습한 첫 파일럿

공개 피아노 연주에서 누락음과 추가음을 예측했다. 처음 보는 두 곡에서 결합 모델은 음원만 쓰거나 악보만 쓰는 신경망보다 높은 F1을 보였다. 같은 음원으로 구동한 기존 Transkun 전사와 DTW 매칭이 두 오류 유형 모두에서 가장 정확했다.

| 방법 | 누락음 F1 | 추가음 F1 |
|---|---:|---:|
| 오디오만 | 0.010 | 0.060 |
| 악보만 | 0.041 | 0.013 |
| 오디오로 정렬한 악보만 | 0.042 | 0.007 |
| 악보와 오디오 결합 | 0.091 | 0.105 |
| Transkun + DTW | **0.282** | **0.708** |

학습 4곡, 검증 2곡, 테스트 2곡이다. 테스트의 누락음 99개 중 결합 모델이 맞힌 것은 21개였고, 오검출은 344개였다. 추가음 144개 중 23개를 맞혔고 오검출은 272개였다. 기준 모델은 각각 50개와 132개를 맞혔다. 각 곡별 집계와 검증에서 선택한 임곗값을 확인할 수 있다. [곡 목록](manifest.csv) · [신경망 집계](neural.json) · [기준 모델 집계](dtw.json)

## 학습과 평가 방법

- 공식 분할에서 작곡가·제목이 다른 짧은 작품을 선정했다. 여러 분할에 걸친 작품과 미리 살펴본 스카를라티 K.118은 제외했다. 한 곡의 모든 구간은 같은 분할에 들어간다. 이번 수치는 합성 연주 두 곡을 합산한 탐색 결과다.
- 신경망의 음향 입력은 20ms 간격의 88음 CQT 크기와 그 변화량이다. 악보 입력은 88음의 시작점을 기록한 격자다. 결합 모델에서는 음원에서 생성한 Transkun 전사로 악보의 시간축을 정렬한다. 두 합성곱 인코더의 출력과 원소별 곱에서 누락·추가 확률을 낸다. 원본 연주 MIDI는 진단용으로만 쓴다.
- 네 신경망을 동일한 구조와 시드로 24회 학습했다. 각 모델의 두 임곗값은 검증 곡의 음표 F1으로 선택했다. 독립적인 악보 입력의 효과와 전사 기반 시간 정렬의 효과를 구분하기 위해 원래 악보만 쓰는 경우와 정렬한 악보만 쓰는 경우를 모두 측정했다.
- 평가는 곡별로 **같은 MIDI 음높이, 연주 시간 기준 시작점 ±50ms, 일대일 대응**을 적용한 뒤 곡들의 검출 수를 합산한다. 기존 모델이 다른 음을 쳤다고 판단한 경우 기준 음의 누락과 연주 음의 추가를 각각 채점했다.

## 같은 연주에서 악보 한 음을 바꾼 결과

별도의 스카를라티 K.118에서 정답상 올바르게 연주된 A5를 선택했다. 녹음과 시간 정렬을 고정하고 1.54초의 악보 입력에서 A5 하나를 삭제했다. 결합 모델의 해당 추가음 점수는 0.969에서 0.983으로 올랐다. 임곗값은 0.95였고 수정 전에도 이미 오검출이어서 기대했던 판정 전환은 실패했다. 다른 지점에서 추가음 판정 하나가 늘었다. 이는 정렬 이후 입력 한 칸을 수정한 실험이다. [입력 변경 실험](score_edit.json)

오류가 하나도 없고 실제로 음을 연주한 5초 구간만 따로 검사했다. 테스트 두 곡에서 조건을 만족한 구간은 단 하나였다. 그 구간의 오경보는 결합 모델 5건, 기존 방식 3건이었다. 정상 연주의 분당 오경보를 안정적으로 추정하려면 더 긴 무오류 녹음이 필요하다. [오경보 집계](false_alerts.json)

기존 클레멘티 실제 녹음에서도 같은 방식으로 악보 입력 한 음을 제거했다. 약 1.56초의 C3에서 추가음 판정이 생겼다. 전곡의 추가음 예측은 364건에서 366건으로 늘어, 변화가 대상 음에만 국한되지는 않았다. 이 녹음은 공개 테스트 F1 산출에서 제외했다. [실제 녹음 재생 데모](../../../reports/take01_joint.html)

## 재현

모든 명령은 프로젝트 루트에서 실행한다. 기존 전처리와 기준 평가에는 `uv sync --locked`로 설치한 Python 3.11 환경을 쓴다. 이 서버의 Conda Python 3.11을 쓰는 셸에서는 `LD_LIBRARY_PATH=/home/user/miniconda3/lib`가 필요하다. 아래 `prep` 함수는 이를 전처리 프로세스에만 적용한다.

```bash
prep() { env LD_LIBRARY_PATH=/home/user/miniconda3/lib .venv/bin/python "$@"; }
prep -m pytest -q
prep -m experiments.maestro_e_pilot_data --fetch
```

GPU 실행에는 PyTorch 2.5.1+cu121과 NumPy 1.26.4가 설치된 서버의 DIlab Python 3.12를 썼다. 그 환경을 읽는 프로젝트 전용 가상환경에 전사기 의존성을 설치한다. `requirements-transkun.txt`는 이 서버 환경에 추가한 패키지 목록이다.

```bash
uv venv --python /home/user/miniconda3/envs/DIlab/bin/python --system-site-packages .venv-gpu
uv pip install --python .venv-gpu/bin/python --no-deps -r experiments/requirements-transkun.txt
gpu() { env CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-gpu/bin/python "$@"; }
pilot=experiments/results/maestro_e_pilot
gpu -m experiments.maestro_e_transcribe --manifest "$pilot/manifest.csv"
prep -m experiments.maestro_e_features --manifest "$pilot/manifest.csv"
prep -m experiments.maestro_e_baseline --manifest "$pilot/manifest.csv" --out "$pilot/dtw.json"
gpu -m experiments.maestro_e_train
gpu -m experiments.maestro_e_false_alerts
```

별도의 진단 곡은 학습에 사용하지 않는다. 이 곡의 연주 시간 3.60–11.60초를 듣고 실제 정답이 놓인 위치를 확인하거나, 고정한 모델로 악보 입력 변경 실험을 반복할 수 있다.

```bash
diagnostic=MIDI-UNPROCESSED_01-03_R1_2014_MID--AUDIO_01_R1_2014_wav--1
prep -m src.maestro_e_fetch "$diagnostic"
prep -m experiments.maestro_e_preview "data/maestro_e/$diagnostic" --out reports/maestro_e_sample.html
gpu -m experiments.maestro_e_transcribe --sample-id "$diagnostic"
prep -m experiments.maestro_e_features --sample-id "$diagnostic"
gpu -m experiments.maestro_e_score_edit
```

공개 데이터의 원본, 전사 MIDI, 학습용 배열, 체크포인트는 각각 `data/maestro_e/`, `experiments/outputs/maestro_e_baseline/`, `experiments/outputs/maestro_e_features/`, `experiments/outputs/maestro_e_models/`에 저장된다. [데이터 출처](../../../data/SOURCES.md)

이번 파일럿에서는 Codex를 사용해 수집·전처리·학습·평가 코드를 작성하고, GPU 실험과 결과 집계, 데모 및 재현 문서 작성을 수행했다. 가져온 기존 프로젝트의 악보 파서, 정렬기, 전사 설정을 재사용했다.
