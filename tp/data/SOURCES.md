# 데이터 출처

| 파일 | 내용 | 출처 | 비고 |
|---|---|---|---|
| `scores/clementi-sonatina-op36no1-1st.mxl` | Clementi, Sonatina Op.36 No.1, 1악장 (MusicXML) | https://pianosoloist.app/songs/clementi-sonatina-op36no1-1st (2026-11-23 다운로드) | 원곡은 퍼블릭 도메인. MusicXML 전사본의 이용 조건은 사이트 약관 확인 필요 |
| `scores/twinkle_*.musicxml`, `midi/twinkle_*.mid` | Twinkle Twinkle Little Star (전래 동요) | `src/fixtures.py` 로 직접 생성 | 퍼블릭 도메인 |
| `scores/ode_melody.musicxml`, `midi/ode_melody.mid` | Beethoven 교향곡 9번 4악장 주제 멜로디 | `src/fixtures.py` 로 직접 생성 | 퍼블릭 도메인 |
| (테스트 전용) `bach/bwv66.6` | J.S. Bach 코랄 BWV 66.6 | music21 내장 corpus | 퍼블릭 도메인 |

MAESTRO-E는 피아노 연주 MIDI에 오류를 주입하고 합성한 음원, 기준 악보 MIDI, 정상·누락·추가 음표 라벨을 제공한다. 고정 리비전 `a19636a7a82682c685340436001fee958ce164d6`에서 파일럿 8곡, 별도 진단곡 1곡, 후속 실험용 36곡을 받았다. 후속 실험의 학습 24곡, 검증 6곡, 테스트 6곡은 작품이 겹치지 않는다. 각 곡의 로컬 `provenance.json`에는 원본 경로와 SHA-256이 들어 있다. 저장소의 실제 클레멘티 연주와 합성 데이터의 결과는 따로 집계한다. [파일럿 곡 목록](../experiments/results/maestro_e_pilot/manifest.csv) · [후속 실험 곡 목록](../experiments/results/maestro_e_verifier/manifest.csv) · [공식 데이터 카드](https://huggingface.co/datasets/ben2002chou/MAESTRO-E) · [오류 생성 연구](https://arxiv.org/abs/2501.02030)

악보의 예상 음높이·시각과 음원을 직접 비교하는 실험에서는 같은 리비전에서 별도로 18곡을 받았다. 공식 검증 8곡은 임곗값 보정에, 공식 테스트 10곡은 최종 평가에 사용한다. 이전 작품과 같은 작품 번호를 제외하고, 원본 파일명에서 연도·참가 번호를 식별할 수 있는 녹음 중 서로 다른 그룹을 골랐다. 같은 사람이 여러 해 참가했는지는 이 자료로 확인할 수 없다. [새 작품 목록과 녹음 그룹](../experiments/results/maestro_e_concordance/manifest.csv)

바꿔 친 음의 쌍을 평가할 때는 위 자료 중 작품이 다른 40곡의 기준 악보에서 직접 새 음원을 합성했다. 같은 피아노 음색으로 작품당 편집·무편집 연주를 만들고, 바꾼 음표와 별도로 추가·누락한 음표의 기록을 정답으로 썼다. [합성 조건과 작품별 소스](../experiments/results/maestro_e_pairs/manifest.csv) · [생성 코드](../experiments/maestro_e_pair_data.py)

이어지는 실험은 기존 쌍 과제의 학습·검증 작품에서 새 구간을 추출하고, 해당 과제에서 사용하지 않은 8곡을 테스트용으로 따로 합성했다. 치환과 독립적인 추가·누락의 타건 시각 차이를 발췌마다 일치시킨 편집 연주 62개와 같은 조건의 무편집 연주 62개다. [124개 음원의 원본 악보·발췌 위치](../experiments/results/maestro_e_pair_contrast/manifest.csv)
