# 악보와 음원으로 피아노 연주 오경보 줄이기

기존 Transkun 전사와 DTW 악보 정렬이 제안한 음표만 다시 검사했다. 학습에 쓰지 않은 여섯 곡에서 결합 모델은 오경보를 1,055개에서 785개로 줄였지만, 기존에 정확히 찾았던 누락음 150개 중 132개(88.0%)만 남겼다. 사전에 정한 90% 보존 기준은 추가음에서만 달성했다. [실험 기준](protocol.md) · [곡별 전체 결과](metrics.json)

| 테스트 6곡 합산 | 전체 정답 | 맞힌 음표, 전 → 후 | 오경보, 전 → 후 | 정밀도, 전 → 후 | 재현율, 전 → 후 | F1, 전 → 후 |
|---|---:|---:|---:|---:|---:|---:|
| 누락음 | 306 | 150 → 132 | 756 → 574 | 0.166 → 0.187 | 0.490 → 0.431 | 0.248 → 0.261 |
| 추가음 | 442 | 405 → 377 | 299 → 211 | 0.575 → 0.641 | 0.916 → 0.853 | 0.707 → 0.732 |

누락음 오경보는 24.1%, 추가음 오경보는 29.4% 감소했다. 추가음 정검출 보존율은 93.1%였다. 누락음 정검출 18개를 잃었고, 그중 11개가 라흐마니노프 전주곡 Op. 32 No. 12에 집중됐다. 이 곡의 누락음 오경보는 88개 줄었다. 오류가 없고 연주음이 있는 5초 구간은 테스트 세 곡에서만 나왔으며, 총 120초 동안 오경보가 24개에서 22개로 줄었다.

## 악보와 음향 입력이 각각 기여한 정도

모든 모델이 같은 전사·악보 정렬 후보에서 시작한다. 수치 특징 10개에는 후보 음높이, 음표 길이·세기, 같은 음높이의 상대 입력과의 시간 차이 등이 들어간다. 신경망은 후보 위치를 중심으로 음원 CQT와 정렬된 악보의 음표 시작점을 각각 25프레임 × 25음높이로 잘라 합성곱 인코더에 넣는다. 결합 모델은 두 인코더의 출력, 두 출력의 원소별 곱, 수치 특징을 함께 사용한다.

| 같은 후보에 적용한 방법 | 누락음 F1 | 추가음 F1 | 기존 정검출 보존율, 누락 / 추가 |
|---|---:|---:|---:|
| 기존 후보 전체 | 0.248 | 0.707 | 100% / 100% |
| 수치 특징 로지스틱 회귀 | 0.271 | 0.719 | 94.0% / 95.6% |
| 수치 특징 신경망 | 0.276 | 0.735 | 93.3% / 93.1% |
| 수치 특징 + 음향 | 0.270 | 0.741 | 90.0% / 89.9% |
| 수치 특징 + 악보 | 0.275 | 0.739 | 92.0% / 89.9% |
| 수치 특징 + 음향 + 악보 | 0.261 | 0.732 | 88.0% / 93.1% |

수치 특징만 쓰는 신경망이 두 유형 모두에서 결합 모델보다 높은 F1을 기록했다. 고정된 결합 모델에 검증 곡의 같은 음높이·같은 오류 유형 후보끼리 입력 조각을 교환했을 때, 1,456개 중 음향 교환은 92개, 악보 교환은 6개의 최종 판정을 바꿨다. 이 조건에서 결합 모델은 음향 조각에 더 민감했고, 별도 악보 인코더를 추가한 성능 이점은 확인되지 않았다. [검증 입력 교환 결과와 방법별 집계](metrics.json)

## 자료와 판정 기준

공개 MAESTRO-E 합성 연주 76.43분을 작품 단위로 나눴다. 학습 24곡, 검증 6곡, 테스트 6곡이며 이전 파일럿 작품을 제외했다. 같은 연주 세션의 서로 다른 곡은 포함될 수 있다. RTX A5000 GPU에서 Transkun 2.0.1로 실제 음원을 전사하고 각 신경망을 최대 20에포크 학습했다. 검증 손실로 에포크를 고르고, 검증에서 유형별 기존 정검출의 90% 이상을 보존하면서 F1이 가장 높은 임곗값을 고정했다. 결합 모델은 19에포크, 누락음 0.09, 추가음 0.20에서 검증 정검출 91.4%, 93.8%를 각각 보존했다. 테스트에서는 확정된 모델로 같은 음높이와 시작 시각 ±50ms를 기준으로 **전체 정답**과 일대일 대응시켰다. 기존 탐지기가 후보로 제안하지 않은 정답도 미검출에 포함했다. [곡 목록](manifest.csv) · [원본 216개 파일과 전사 36곡 검증](data_audit.json)

## 재현

프로젝트 루트에서 [파일럿 환경 설정](../maestro_e_pilot/README.md)에 따라 `prep`과 `gpu`를 정의한 후 아래 명령을 실행한다.

```bash
manifest=experiments/results/maestro_e_verifier/manifest.csv
prep -m experiments.maestro_e_verifier_data --fetch
gpu -m experiments.maestro_e_transcribe --manifest "$manifest"
prep -m experiments.maestro_e_verifier_features --manifest "$manifest"
gpu -m experiments.maestro_e_verifier_train
```

## 실제 클레멘티 녹음

기존에 저장된 스마트폰 녹음 `take01`에서 후보가 9개에서 8개로 줄었다. 연주자가 확인한 네 번의 음정 오류(15마디 D2 → G2 두 번, 32마디 C4 → D4 두 번)는 각각 누락음과 추가음 한 쌍이 모두 남았다. 제외된 후보는 95.93초의 F4 추가음으로, 별도의 정답 판정은 없다. 실제 녹음 한 곡에서 알려진 네 지점을 점검한 결과다. HTML 파일을 열면 검증 전후 후보를 선택해 해당 구간을 들을 수 있다. [재생 데모](../../../reports/take01_verified.html) · [네 지점의 모델 점수](take01_diagnostic.json) · [연주자가 확인한 위치](../../../data/recordings/takes.json)

```bash
bundle=experiments/outputs/performance_demo/take01_verified.npz
prep -m experiments.performance_demo prepare --verifier-inputs \
  --audio data/recordings/audio/take01.m4a --score data/scores/clementi-sonatina-op36no1-1st.mxl \
  --transcription data/recordings/transcribed/take01.mid --ffmpeg /home/user/miniconda3/bin/ffmpeg \
  --section 1-15 --section 1-15 --section 16-38 --section 16-38 --bundle "$bundle"
gpu -m experiments.performance_demo verify --bundle "$bundle" --out reports/take01_verified.html
```
