# 18단계 평가 자료 읽기

[연구 목차](../../../research/12-18/README.md) · [판정 기준](../../../research/12-18/18-plan.md) · [재현 명령](../../../src/mrs/reproduce.md) · [사용법](../../../src/mrs/README.md)

## 채점 전 공개한 기록

* [원래 분할의 예측과 측정](https://github.com/wldyd920/Mathematical-Representation-Search/tree/271a340/results/12-18/18) · 주 평가 30종과 보조 2종, 시험 48,438건. [예측표](predictions.csv)와 [실행표](commitments.csv)는 서로 다른 단위다.
* [128건씩 처리한 비교 모델](https://github.com/wldyd920/Mathematical-Representation-Search/tree/a609cf4/results/12-18/18) · 원본과 대조한 2종 및 메모리 한도에 걸린 9종. [처리 기록](batch_log.csv) · [예측](batch_predictions.csv)
* [회귀 배열을 덜 복사한 검산](https://github.com/wldyd920/Mathematical-Representation-Search/tree/1339916/results/12-18/18) · 32종에 적용해 31종을 완료했다. [처리 기록](storage_log.csv) · [예측](storage_predictions.csv)

### 어떤 파일에 무엇이 있나?

| 파일 | 읽는 법 |
|---|---|
| [inputs](inputs.csv) | 훈련·시험 수와 채널·길이, 실제 입력 크기, 중복 수, 입력 해시. sealed가 본 평가이고 oracle은 이전 연구에 노출된 보조 자료다. |
| [predictions](predictions.csv) | 원래 TEST 순서의 0부터 시작하는 행 번호와 분류 결과. 정답은 포함하지 않는다. 각 원본 TRAIN 라벨을 소문자 문자열로 정렬한 뒤 0부터 번호를 붙였다. overlap은 훈련 자료에 같은 변환 입력이 있는 시험 사례다. |
| [commitments](commitments.csv) | 한 행이 한 번의 학습과 예측이다. 선택한 식, 비중, 규제값, 훈련 및 추론 시간(초), 메모리(MiB), 반복 순서와 예측 해시를 보관한다. 448회 자체 실행, 69회 원래 MR-Hydra, 13회 축소 실행을 합친 530행이다. |
| [estimates](estimates.csv) | 32종 × 8식의 예상 성적(%)과 예상 학습 시간(초). 어느 열에도 시험 성적을 입력하지 않았다. |
| [initialization](initialization.csv) · [exclusions](exclusions.csv) | 데이터 읽기와 예열, 작업 단위별 중단 사유. 참조 구현의 중단은 비교할 성적이 없다는 뜻이다. |
| [sha256](sha256.csv) · [code](code.csv) | 예측 파일과 코드의 SHA-256. 배열 해시는 형태, 데이터 형식과 연속 바이트를 함께 사용한다. |

`mrs`는 **학습한 추천기**, `direct`는 **같은 축소 시험의 적중률 1위**, `mrh`는 **aeon의 MultiRocket-Hydra**다. 나머지 8열은 [고정한 식의 설명](../../../src/mrs/README.md)을 참고한다. `_limited`는 훈련 표본 자체를 줄인 별도 실행이다. 훈련 정답을 전부 사용하고 기저만 줄이는 주 모델의 근사와 구분한다.

[주 평가 60개 파일의 원자료 목록](../sealed_files.csv) · [보조 4개](../oracle_files.csv) · [배포 판본](version_check.csv) · [비교 결과 출처](../references.csv) · [반복 훈련 행의 출처](fold_files.csv)
