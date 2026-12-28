# 18 · 무엇과 비교해야 최고 기록이라고 할 수 있을까?

[전체](README.md) · [앞서 대조한 원자료](12-review.md) · [출처 감사](provenance.md) · 2026-12-28 KST, 최종 예측과 채점 전

단변량의 30회 평균, 다변량의 기본 분할, 특정 조건에서의 속도는 서로 다른 기록이다. 최신 논문, 저자 구현, 공식 결과와 분할 생성기를 함께 확인했다. 18단계 후보를 연구하는 동안 18단계의 비교 점수를 추천 입력이나 후보 선정에 사용하지 않는다.

### 확인한 성능 기준

| 비교 | 일차 근거 | 18단계에 적용할 조건 |
|---|---|---|
| 단변량 142종 | [Bake Off Redux](https://link.springer.com/article/10.1007/s10618-024-01022-1) · [실험 코드](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/blob/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62/run_experiments.py) · [공식 결과](https://timeseriesclassification.com/results.php) | HC2, MR-Hydra, QUANT 등 공개 40방법을 대조한다. 원본 112종은 Java 방식, 추가 30종은 PF 등 예외를 별도로 봐야 한다. 분할 0이 원래 분할이다. |
| 최신 표현 결합 | [TIGER 원문 15쪽](https://arxiv.org/pdf/2610.06156#page=15) · [훈련 인덱스](https://github.com/johannfaouzi/TIGER/tree/1a48aacfdade93fa6b30b90d6f3a40b0dd1762c8/PythonResampleIndices) · [읽는 방식](https://github.com/johannfaouzi/TIGER/blob/1a48aacfdade93fa6b30b90d6f3a40b0dd1762c8/src/experiments/common.py) | 해당 논문은 142종에서 비교한 6방법 중 평균 정확도가 가장 높다고 보고했다. TIGER와 해당 저장소가 재현한 KG-MTP를 포함한다. 외부 TabICLv2도 쓰며 일부 과제가 개발에 쓰였다. |
| 축소 실험과 비슷한 선택 | [CADENCE 원문](https://arxiv.org/pdf/2609.35929) · [분할 및 학습](https://github.com/onisa-jr/CADENCE/blob/5a6a4109c627c3ecbd05c5a3f6940377d1e6e2d7/evaluate.py) · [QUANT 구현](https://github.com/angus924/quant/blob/f3907f7e531b6a304e3c54310869a0023a9e0fd6/code/run.py) | 복수 경로를 내부 검증으로 고르는 선례다. 별도의 109종 결과나 제공된 142종 표의 반올림 값을 독립적인 두 연구처럼 중복 집계하지 않는다. |
| 외부 학습 | [TS-ICL v2 기술보고서 11·30쪽](https://arxiv.org/pdf/2612.13610#page=11) · [실제 분할 코드](https://github.com/edf-lab/ts-icl/blob/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/ucr/tsicl_ucr.py) | 모델 고정 후 합성곱·릿지를 결합해 UCR 평균 순위 선두를 보고했다. 128종과 공통 112종, 평균 정확도와 순위, 사전학습 사용 여부를 나눈다. |
| 다변량 | [Multiverse 논문](https://arxiv.org/abs/2603.20352) · [규약](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/docs/evaluation.md) · [리더보드 설명](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/docs/leaderboard.md) | 자료가 주는 기본 TRAIN으로 적합하고 TEST로 한 번 평가하는 것이 기본이다. 32개 공개 방법의 자료별 값을 비교한다. 핵심 65종과 전 지표가 갖춰진 공통 과제의 순위는 따로 계산된다. |
| 다변량 후속 | [Masht의 표와 출처](https://github.com/joschac/masht/tree/df5314b7d55dc7199e669c18be5f7e19b5496230/results) · [MS4N](https://arxiv.org/abs/2605.27406) · [MONSTER](https://arxiv.org/abs/2502.15122) | 외부 TabPFN 사용 자료를 추가 표에 둔다. 다른 아카이브와의 이름 일치는 동등한 분할의 근거가 아니다. 같은 조건인지 자료별로 확인한다. |

### 혼동하기 쉬운 세 가지

1. **30회 반복**이라는 말만으로는 같은 문제가 아니다. [Java의 클래스별 추출](https://github.com/time-series-machine-learning/tsml/blob/2fee42c5ca73d0f920c26d7be118597cb7de151c/src/main/java/utilities/InstanceTools.java), [Weka 섞기](https://github.com/time-series-machine-learning/tsml/blob/2fee42c5ca73d0f920c26d7be118597cb7de151c/src/main/java/weka/core/Instances.java), [tsml-eval](https://github.com/time-series-machine-learning/tsml-eval/blob/c3eeddb10224710d30cf511c24b3863881f39e7a/tsml_eval/utils/resampling.py), [aeon](https://github.com/aeon-toolkit/aeon/blob/bad0c718b18e161ecbeccf2a73d985ee7325c9c4/aeon/benchmarking/resampling.py)을 대조했다. 표본을 합친 순서, 클래스 순서, 난수 구현과 양쪽 인덱스를 확인한다. 순서와 구성원의 일치를 분리한다.
2. [UCR 출처 감사](https://arxiv.org/abs/2611.09843)는 피험자·기간이 두 분할을 넘나드는 문제와 원래 과제의 변형을 지적했다. 반복 분할은 알고리즘 변동성 확인용이다. 새 사람이나 미래에 대한 독립 검증으로 세지 않는다. 같은 원천에서 파생된 과제와 기본 입력 중복의 민감도를 보고한다.
3. [공개 점수 목록과 해시](../../results/12-18/references.csv)의 자료명·원자료 버전·분할·시험 수·점수 단위를 대조한다. 전체 문자열이 같아도 시험 수와 맞지 않으면 제외한다. 전처리판의 별칭, 사전학습, 공식 순위와 자체 재현, 측정 환경이 다른 시간은 구분한다. 후보 최고점은 개별 원문·코드와 후속 결과를 다시 찾는다.

조회할 수 있었던 정정과 반론, 공식 저장소의 현재 버전에서 모든 신·구 방법을 동일 조건으로 매긴 단일 순위는 확인되지 않았다. 사전논문은 저자 보고로 표시한다. [17단계](17-plan.md)의 원리와 가까운 표본 실측, 자동 선택, 다중 커널, 회귀, 투영에는 선례가 있다. 이들을 조합했다는 사실만으로 세계 최초를 주장하지 않는다.

### 배포 버전 확인

[대조 코드](../../src/mrs/versions18.py) · [64개 파일의 배포 번호와 크기](../../results/12-18/18/version_check.csv) · [메모리 한도 보조 실험](18-memory-plan.md) · [검산 범위](18-checks.md)

[TIGER 환경 파일](https://github.com/johannfaouzi/TIGER/blob/1a48aacfdade93fa6b30b90d6f3a40b0dd1762c8/requirements.txt)이 지정한 aeon 1.6.0의 [배포 번호](https://github.com/aeon-toolkit/aeon/blob/b694b1c03c0a753cc844dcb9ee357d77ca6bda6b/aeon/datasets/tsc_datasets.py)와 [불러오기 코드](https://github.com/aeon-toolkit/aeon/blob/b694b1c03c0a753cc844dcb9ee357d77ca6bda6b/aeon/datasets/_data_loaders.py)를 [자료 목록](../../src/mrs/sources.py)과 대조했다. 여기서 1.6.0은 자료 버전 확인용이다. 직접 실행한 MR-Hydra는 1.3.0이다.

* 주 평가 30종 중 29종과 보조 2종에서 파일의 배포 번호와 메타데이터가 일치한다. BenzeneConcentration은 [이전 배포](https://zenodo.org/records/18498580)와 [사용한 배포](https://zenodo.org/records/23060100)의 크기가 다르다. 점수 비교에서 제외하고 값·행·정답의 일치 여부를 따로 확인한다.
* [TIGER의 로더](https://github.com/johannfaouzi/TIGER/blob/1a48aacfdade93fa6b30b90d6f3a40b0dd1762c8/src/experiments/common.py)는 길이와 결측을 정리한 파일을 우선한다. 이 설정을 적용하면 단변량 8종 모두 파일명도 일치한다. TS-ICL은 기본 파일을 부르므로 두 별칭을 같은 판본으로 간주하지 않는다. 어느 경우도 저자 컴퓨터의 실제 파일 해시까지 확인한 것은 아니다.

### 부가적인 문헌 대조

[Southampton의 142편 조사 초록](https://eprints.soton.ac.uk/512258/)과 [Multiverse에서 정리한 문헌별 표](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/published_results)를 확인했다. 조사 논문의 PDF는 해당 서버에서 열리지 않았다. [Multiverse 원문 6쪽과 24쪽](https://arxiv.org/pdf/2603.20352#page=6)이 설명하는 길이 처리·부분집합·재분할 차이를 적용한다. 그 원문 24쪽은 66종과 17개 방법을, [고정한 저장소의 안내](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/README.md)는 핵심 65종을 다룬다. 우리가 확인하는 32개 방법은 이 저장소에 있는 전체 자료별 결과 파일 기준이다. MRS의 22개 다변량 과제로 전체 순위를 매기지 않는다.

채점 전에는 [118개 CSV의 목록과 파일 식별자](../../results/12-18/18/survey_files.csv)만 고정했다. 원래 분할 채점 이후 [대조 코드](../../src/mrs/survey18.py)로 관련 자료가 어느 표에 실렸는지 확인한다. 이 자료에는 저자의 새 방법과 타 논문에서 인용한 수치가 함께 실릴 수 있다. 행 이름이 같아도 평가 규약과 시험 수, 반올림 단위와 출처를 원문에서 대조하기 전에는 직접 비교나 기록 판정에 쓰지 않는다.

### 결과 확인 후 다시 살펴본 자료

2026-12-28 KST. 아래는 채점 전 계획에 이어 추가한 확인 기록이다. [Multiverse의 리더보드 작성법](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/docs/leaderboard.md)은 평가할 자료와 방법을 지정해 표를 만드는 방식이다. 선택한 표에서 가장 좋은 결과와 공개된 모든 연구의 최고점을 구별했다.

| 확인한 근거 | 반영한 내용 |
|---|---|
| [XEM v5](https://arxiv.org/abs/2005.03645) · [코드](https://github.com/XAIseries/XEM/tree/b27544ae39c661082df49b629c1fabb269ef0dae) | [EigenWorms의 원래 분할](18-audit.md)에 이미 RFM 100% 보고가 있다. 후속 인용을 별개의 재현으로 세지 않았다. |
| [Rehab-Pile v2](https://arxiv.org/abs/2507.21018) · [데이터 경로와 결과](https://github.com/MSD-IRIMAS/DeepRehabPile/tree/f7e4d81502a668bfc2c126105777f328b6259d8c) · [ClinCards](https://arxiv.org/pdf/2612.23072#page=4) | [조정 동작 5개 분할](18-candidates.md)에서 비교했다. ClinCards의 REHAB26 표는 다른 자료의 14개 범주를 평가해 합치지 않았다. |
| [TS-ICL v2](https://arxiv.org/abs/2612.13610) · [다변량 자료와 코드](https://github.com/edf-lab/ts-icl/tree/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/uea) · [TIGER](https://github.com/johannfaouzi/TIGER/tree/1a48aacfdade93fa6b30b90d6f3a40b0dd1762c8) | [반복 평가 14종](18-repeat.md)에서 단변량의 배포 인덱스, 다변량의 계층별 무작위 순열, 논문에서 선택한 열을 대조했다. |

위 다섯 코드 저장소와 [tsml-eval](https://github.com/time-series-machine-learning/tsml-eval/tree/c3eeddb10224710d30cf511c24b3863881f39e7a), [2024 단변량 비교](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/tree/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62), [Masht](https://github.com/joschac/masht/tree/df5314b7d55dc7199e669c18be5f7e19b5496230)의 기본 브랜치 최신 커밋은 확인 시점에 위 링크의 판본과 같았다. 세 후보의 판정을 뒤집는 공식 정정은 확인하지 못했다. 다른 이름으로 발표된 방법이나 독립 분할 전체를 망라한다고 볼 수 없으며 세계 최초 또는 최고라는 결론을 내리지 않았다.
