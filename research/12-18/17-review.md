# 17 · 자동 설계 시스템을 어떻게 평가해야 하나?

[전체](README.md) · 2026-12-28 KST

| 질문 | 대조한 원자료 | 17단계 판단 |
|---|---|---|
| 데이터만 보고 알고리즘을 고를 수 있나? | [시계열 분류기 추천](https://www.sciencedirect.com/science/article/pii/S0031320322001522), [Zero-Shot AutoML](https://arxiv.org/abs/2206.08476)과 [공개 실험](https://github.com/automl/zero-shot-automl-with-pretrained-models/tree/ec68b2800b1ad07659be8278783596213c8e6e72) | 전체 평균, 데이터 요약, 저비용 실측, 실제 훈련을 나눠 평가한다. |
| 탐색을 줄이는 것이 중요한가? | [CAPS](https://www.vldb.org/pvldb/vol19/p1427-kontaxakis.pdf)의 [비용 모델](https://github.com/akontaxakis/CAPS/blob/8d97cb530d7a67bb8e3cbf9eab050c7ba0e07ddc/caps/components/Cost_estimator/pipeline_estimator.py)과 [선택 코드](https://github.com/akontaxakis/CAPS/blob/8d97cb530d7a67bb8e3cbf9eab050c7ba0e07ddc/caps/components/selection_algorithms/caps_selection.py), [교차검증 조기 종료](https://proceedings.mlr.press/v256/bergman24a.html) | 실제 시간에 설명변수와 선택기를 만드는 비용을 포함한다. 실제 절약 시간과 생략한 후보 수를 따로 표시한다. |
| 무엇을 생성하나? | [실행 가능한 파이프라인 진화](https://arxiv.org/abs/2608.16416), [시계열 효율 연구와 Hydrant](https://arxiv.org/abs/2604.07953), [위치와 풀링](15-review.md) | 편집·재실행 가능한 프로그램이 선행 연구에 존재한다. 단일 환경에서 실행되는 명시적인 프로그램과 순수 수치 모델을 저장한다. 정확도, 자원 사용량, 학습과 추론을 분리한다. |
| 비중을 결정하는 수식은 새로운가? | [스태킹 선행 연구](15-followup.md), [상관을 단순화한 이차계획과 임계 선택](https://pages.stern.nyu.edu/~eelton/papers/76-dec.pdf) | 유사한 수학적 구조가 오래전부터 존재한다. 잔차 행렬에서 적은 수의 요약값을 구했을 때 성능이 얼마나 보존되는지 검증한다. |
| 비용 · 규모에 따른 한계는? | [FALKON](https://proceedings.neurips.cc/paper_files/paper/2017/file/05546b0e38ab9175cd905eebcc6ebb76-Paper.pdf)의 [대표 표본 선택](https://github.com/FalkonML/falkon/blob/03e9eebcb54b818e9033bb97fe6bdc89dc445c6e/falkon/center_selection.py), [OpenML AutoML Benchmark](https://github.com/openml/automlbenchmark/blob/dfe8d21871e2dec2b7cab6c9fbfe3575ce4dadc6/amlb/benchmark.py) | 전체 사례를 한 번에 메모리에 올리는 경우와 대표점에 투영하는 경우를 구분한다. 훈련 자료를 어디까지 썼는지 명시한다. |
| 새로운 원천에서 오차 구간도 신뢰할 수 있나? | [계층 자료의 예측 구간](https://arxiv.org/abs/2306.06342), [시계열 자료 이동](https://arxiv.org/abs/2601.09018) | 가까운 파생 과제를 같은 출처로 묶고 보정 자료를 분리한다. 실제 자료 이동에서는 경험적 포함 비율만 보고한다. |

시계열 성적은 [Bake Off Redux](https://link.springer.com/article/10.1007/s10618-024-01022-1), [Multiverse](https://arxiv.org/abs/2603.20352), [신규 방법과 공식 코드](15-review.md)를 기준으로 확인했다. 후속 평가·정정과 저장소까지 대조한 범위에서 공통적인 최고 기록 하나로 판정할 수 없었다. 기본 분할과 재분할 평균, 외부 사전학습과 과제 내부 훈련을 구별한다. 독립 대조는 18단계 직전에 다시 검토한다.
