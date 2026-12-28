# 18 · 같은 시험을 반복한다는 말의 조건

[30회 결과](18-repeat.md) · [주 실험](18-plan.md) · [문헌과 평가 규약](18-review.md) · [공개 240개 파일](../../results/12-18/18/fold_files.csv) · [무결성 검사 코드](../../src/mrs/folds18.py)

**2026-12-28 KST, 기본 분할 예측 진행 중.** 본 문서는 원래 시험 정답·자료별 공개 성적을 보기 전에 정한 추가 분석이다. 30개 기본 분할이 주 평가라는 점은 동일하다. 재분할 자료를 만드는 작업은 기본 분할의 예측을 원격에 고정하고 채점한 뒤 시작한다.

### 대응 가능한 공개 자료가 더 있었다

[TS-ICL v2 다변량 26종의 780개 결과 설명](https://github.com/edf-lab/ts-icl/tree/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/uea/reference)과 [UEA 코드](https://github.com/edf-lab/ts-icl/blob/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/uea/tsicl_uea.py)는 [단변량](https://github.com/edf-lab/ts-icl/tree/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/ucr/reference)과 동일한 분할 함수를 사용한다. 외부 사전학습을 활용하는 방법이며, 보고서의 대표값은 단변량 auto, 다변량 auto_cov다. 이 자료와 겹치는 6종을 추가로 비교한다. 기록을 잘 낸 자료만 재평가해 생기는 편향을 줄이기 위해 기본 점수와 무관하게 여섯 개를 모두 포함한다.

[2021 다변량 비교](https://link.springer.com/article/10.1007/s10618-020-00727-3), [HC2 실험 안내](https://timeseriesclassification.com/HC2.php)와 [tsml-eval의 별도 20개 방법 표](https://github.com/time-series-machine-learning/tsml-eval/tree/c3eeddb10224710d30cf511c24b3863881f39e7a/results/classification/Multivariate)도 확인했다. [저장소 설명](https://github.com/time-series-machine-learning/tsml-eval/blob/c3eeddb10224710d30cf511c24b3863881f39e7a/results/README.md)은 출처마다 분할법이 다를 수 있다고 밝힌다. 원래 분할의 호환 행과 반복 평균을 따로 낸다. 같은 기법 이름이 여러 표에 있으면 같은 수치를 반복해서 새 경신 사례로 세지 않는다.

| 범위 | 0번 | 1~29번 |
|---|---|---|
| 단변량 8종 | 원래 예측 | TIGER가 배포한 각 훈련 행과 여집합. [공식 로더](https://github.com/johannfaouzi/TIGER/blob/1a48aacfdade93fa6b30b90d6f3a40b0dd1762c8/src/experiments/common.py)처럼 원래 훈련 뒤 원래 시험 순서로 이어 붙인다. |
| 다변량 6종 | 원래 예측 | TS-ICL v2가 사용하는 [aeon의 계층 추출](https://github.com/aeon-toolkit/aeon/blob/bad0c718b18e161ecbeccf2a73d985ee7325c9c4/aeon/benchmarking/resampling.py)과 동일한 클래스별 무작위 순열을 적용한다. |
| 단변량의 추가 비교 | 원래 예측 | 위 인덱스와 Python 분할이 다르고 TS-ICL과 버전도 대응할 경우 Python 분할도 별도로 비교한다. 기존 112종은 [Java 난수](https://docs.oracle.com/javase/8/docs/api/java/util/Random.html)와 [클래스별 순열](18-review.md)의 구성도 대조한다. |

단변량은 HandOutlines, MixedShapesRegularTrain, Colposcopy, Covid3Month_disc, KeplerLightCurves, MelbournePedestrian_nmv, PLAID_eq, Tools다. 다변량은 DuckDuckGeese, EigenWorms, FaceDetection, MotorImagery, PEMS-SF, PenDigits다. 별칭 두 종은 전처리와 사례 일치가 입증될 때까지 보조로 둔다. 인덱스의 범위·중복·분할별 표본 수·클래스 분포를 확인한다. 인덱스가 일치하지 않거나 원문과 파일 버전이 다른 경우 이를 숨기지 않고 분리한다.

### 판정

각 분할에 고정된 MRS를 처음부터 다시 적합한다. 후보·계수·경로 선택은 그 분할의 훈련에서만 수행한다. 30회 과제 평균 정확도, 분할별 차이의 중앙과 범위 및 0번 대비 변화를 비교한다. 주 비교는 8종에서 TIGER, 6종에서 TS-ICL v2 auto_cov다. 이름, 길이, 채널, 판본, 표본 수가 맞는지 확인하고 일치 정도를 함께 적는다. 공식 훈련/시험과 다르거나 사전학습이 있는 방법과의 우열은 조건을 명시한다.

30회 측정은 같은 사례를 여러 번 사용하므로 30개 독립 관측으로 검정하지 않는다. 출처를 단위로 계산하고 여덟 개 또는 여섯 개뿐인 출처 수에 따른 불확실성을 명시한다. 30회 평균에서의 사례별 최고와 공식 전체 아카이브 순위를 구별한다. 결과에 따라 모델을 손보는 용도로는 사용하지 않는다.
