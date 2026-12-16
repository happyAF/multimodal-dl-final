# 바꿔 친 음을 한 쌍으로 표시하기

기존 정렬 규칙은 실제 클레멘티 연주에서 연주자가 확인한 네 지점을 모두 `예상 음 → 연주 음`으로 표시했다. 새 결합 모델이 그중 두 지점을 제외했고, 합성 테스트에서는 규칙의 오경보를 줄이지 못했다. 재생 화면은 기본으로 정렬 규칙의 모든 후보와 각 후보에 대한 모델 판정을 함께 보여 준다. [클레멘티 녹음과 악보로 비교하기](../../../reports/take01_pairs.html)

## 합성 테스트 10곡에서 찾은 쌍

| 방법 | 맞힌 쌍 / 정답 100쌍 | 잘못 연결한 쌍 | 전체 쌍 F1 | 후보 순위 AP | 독립적인 누락과 추가를 잘못 묶은 수 |
|---|---:|---:|---:|---:|---:|
| 정렬 규칙 | 100 | 13 | 0.939 | 0.885 | 10 |
| 수치 특징 신경망 | 100 | 13 | 0.939 | 0.923 | 10 |
| 수치 특징 + 음향 | 96 | 12 | 0.923 | 0.914 | 9 |
| 수치 특징 + 악보 | 100 | 13 | 0.939 | 0.916 | 10 |
| 수치 특징 + 음향 + 악보 | 100 | 13 | 0.939 | 0.889 | 10 |

각 쌍은 악보 음표 ID·예상 음높이·실제 연주 음높이가 모두 같고, 연주 시작점이 정답 시각의 ±50ms 안에 있을 때만 정검출이다. 전체 정답에 대해 정밀도·재현율·F1을 계산하고, 후보 순위 AP는 정렬 규칙이 제안한 동일한 후보끼리 비교했다. 테스트의 규칙과 결합 모델 모두 정밀도 88.5%, 재현율 100%였다. 정답 100쌍을 보존했지만 오경보 감소와 F1 향상 목표에는 미달했다. 두 방식이 테스트 113개 후보 모두에서 같은 판정을 내려 작품 단위 재표집에서도 F1 차이의 95% 구간이 [0, 0]이었다. 이 값은 측정한 작품에서 두 방식의 판정이 일치했다는 뜻이다. [작품·조건별 평가 결과](test.json) · [고정 임곗값](calibration.json)

테스트의 편집 음원에는 바꿔 친 음 100쌍 외에 독립적인 누락과 추가가 각각 40개씩 있었다. 오경보 13개 중 10개는 별도로 삭제한 악보 음과 별도로 삽입한 연주 음을 하나의 음정 오류로 묶은 사례였다. 무편집 음원 10개(총 4분 31초)에서는 규칙과 모델 모두 오경보가 없었다. 모든 합성 음원은 한 피아노 음색으로 만들었다. [음원·전사·편집 검증](data_audit.json)

학습 자료 24곡에서 규칙이 낸 후보는 269쌍이었고, 그중 오경보는 34쌍이었다. 규칙이 미리 제안하지 않은 쌍을 모델이 새로 찾을 수는 없다. 검증 6곡에서 결합 모델은 임곗값 0.54로 규칙 정검출 59쌍을 모두 보존하고 오경보 13개를 12개로 줄였다. 표의 테스트 결과는 이 값을 그대로 적용한 것이다. [GPU 학습 기록](training.json)

## 실제 녹음에서 확인된 네 지점

| 악보 위치 | 악보 음 → 연주 음 | 실제 타건 시각 | 정렬 규칙 | 결합 모델 점수와 판정 |
|---|---|---|---|---|
| 15마디 3박, 두 번 연주 | D2 → G2 | 27.30초, 53.90초 | 두 쌍 모두 검출 | 0.537, 0.536 · 모두 제외 |
| 32마디 1박, 두 번 연주 | C4 → D4 | 83.34초, 124.29초 | 두 쌍 모두 검출 | 0.558, 0.558 · 모두 유지 |

이 녹음에서 규칙의 전체 후보가 네 쌍이었다. 같은 녹음을 MP3로 다시 인코딩하고 GPU 전사부터 실행해도 네 쌍과 모델의 유지·제외 결과가 같았다. 동일 녹음의 파일 형식 호환성 확인으로 집계했다. [연주자 확인 기록](../../../data/recordings/takes.json) · [원본과 MP3의 네 지점 대조](take01_diagnostic.json) · [재생 화면](../../../reports/take01_pairs.html)

## 평가 자료와 모델

공개 악보 40곡에서 약 26초씩 발췌했다. 같은 발췌로 음정 변화 없는 연주와 편집 연주를 한 개씩 만들어 총 80개 음원을 얻었다. 두 음원은 피아노 음색, 템포 변화, 타건 시각과 세기를 공유한다. 편집 연주마다 음 10개를 다른 음높이로 바꾸고, 별도로 4개를 빼고 4개를 추가했다. `D2 → G2`처럼 원래 음의 악보 ID와 실제로 낸 음높이, 타건 시각을 기록한 치환만 정답 쌍이다. 24곡으로 학습하고 6곡으로 에포크와 임곗값을 골랐다. 테스트 10곡은 이 쌍 분류 과제의 학습·검증에서 제외했으며, 앞선 누락음·추가음 과제에서 평가한 작품의 새 합성 발췌다. [검증 계획](protocol.md) · [작품과 녹음 목록](manifest.csv)

Transkun이 WAV에서 전사한 음을 악보와 정렬했다. 규칙은 기존 음표 매칭이 `pitch`로 연결한 두 음을 예상 음 → 연주 음으로 제시한다. 신경망은 같은 쌍을 받아 유지 여부를 한 번만 결정한다. 결합 모델에는 음원과 악보 각각에 작은 합성곱 인코더가 있다. 두 인코더는 전사된 타건 시각을 기준으로 예상 음높이와 연주 음높이에 해당하는 두 조각(25프레임 × 25음높이)을 읽는다. 신경망은 두 출력과 원소별 곱, 기존 후보의 시간·음높이 등 13개 수치 특징을 결합한다. 참조 MusicXML에 타건 세기 정보가 없을 때에는 학습 자료의 관측 평균을 사용한다. [후보·입력 추출](../../maestro_e_pair_features.py) · [학습 코드](../../maestro_e_pair_model.py)

## 재현

프로젝트 루트에서 [기존 환경 설정](../maestro_e_pilot/README.md)의 `prep`, `gpu` 함수를 사용한다. [첫 36곡 실험](../maestro_e_verifier/README.md)과 [음높이·시각 비교 실험](../maestro_e_concordance/README.md)에 사용한 원본 `score.mid`가 필요하다. 로컬 공개 악보로 합성할 때는 `pretty_midi`에 포함된 TimGM6mb 사운드폰트와 TinySoundFont 0.3.7을 쓴다.

```bash
uv pip install --python .venv/bin/python --no-deps tinysoundfont==0.3.7
panel=experiments/results/maestro_e_pairs
clips=experiments/outputs/maestro_e_pairs_data
prep -m experiments.maestro_e_pair_data generate
gpu -m experiments.maestro_e_transcribe --manifest "$panel/manifest.csv" --data-root "$clips" --output-root "$clips"
prep -m experiments.maestro_e_pair_data audit
prep -m experiments.maestro_e_pair_features
gpu -m experiments.maestro_e_pair_model
gpu -m experiments.maestro_e_pair_eval calibrate
gpu -m experiments.maestro_e_pair_eval test
```

같은 편곡의 MP3와 악보가 있으면 다음 명령으로 새 연주를 확인할 수 있다. MusicXML은 마디와 음표 위치도 표시한다. 악보 MIDI도 지원한다. 도돌이표가 있는 연주는 실제 연주 순서에 맞춰 `--section`을 반복 지정한다.

```bash
bundle=experiments/outputs/performance_demo/my_recording_pairs.npz
CUDA_VISIBLE_DEVICES=5 prep -m experiments.performance_demo prepare --pair-inputs \
  --score my_score.musicxml --audio my_recording.mp3 --gpu-python .venv-gpu/bin/python \
  --ffmpeg /home/user/miniconda3/bin/ffmpeg --bundle "$bundle"
gpu -m experiments.performance_demo pairs --bundle "$bundle" --out reports/my_recording_pairs.html
```
