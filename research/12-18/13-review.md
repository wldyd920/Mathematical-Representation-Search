# 13 · 미지 수식을 예측한 선례와 남은 문제

[진행표](README.md) · [실험 계획](13-plan.md) · 조사일 2026-12-28 KST

12단계에서 구조를 없애면 추천이 나빠졌다. 반면 후보 이름만으로도 경쟁할 수 있었다. 처음 보는 연산 계열에서도 구조 정보가 유용한지 분리해야 한다.

| 원문과 구현 | 무엇을 통제할까? |
|---|---|
| [Dyad Ranking](https://ceur-ws.org/Vol-1455/paper-14.pdf), [RankML](https://arxiv.org/abs/1911.00108) | 데이터와 알고리즘의 특성을 짝지어 후보 순위를 미리 정하는 선례가 있다. 고정 목록의 순위와 미지 계열로의 외삽을 구분한다. |
| [KGmetaSP](https://arxiv.org/abs/2603.19888) · [분할 코드](https://github.com/dtai-kg/KGmetaSP/blob/3c2b34fce41a52a5923aa8a0cf3a6ea57cf4533d/pipeline-specific-meta-model-analysis/utils/training_helpers.py) | 미지 데이터, 미지 파이프라인에 대한 평가를 각각 제시한다. 여기서는 학습표에서 양쪽을 동시에 뺀 사각형까지 확인한다. |
| [ModelLens](https://arxiv.org/abs/2605.07075) · [분할 검사](https://github.com/luisrui/ModelLens/blob/71138a5f78a80dd82dd62abd51a17dfe8e7aee66/tests/test_split_config.py) · [순위 학습](https://github.com/luisrui/ModelLens/blob/71138a5f78a80dd82dd62abd51a17dfe8e7aee66/module/procedure/train_pairwise.py) | 공개 성능표와 설명으로 새 모델을 선택하는 발상이 이미 있다. 모델명이나 사전학습 언어모델에 저장된 성적 대신 명시적 연산 속성과 합성 입력에서의 동작을 시험한다. |
| [NAS-Bench-Suite-Zero](https://arxiv.org/abs/2210.03230) · [평가 코드](https://github.com/automl/NASLib/blob/acf6fa43770d7caa7cea0712440b2e9013bf7b07/naslib/evaluators/zc_ensemble_evaluator.py), [희소 이력에서 검색](https://arxiv.org/abs/2610.32179) | 저비용 지표에도 탐색 공간에 대한 편향이 생긴다. 다른 후보 수·과제 수의 순위 수치를 그대로 가져오지 않는다. |
| [E-Gen](https://aclanthology.org/2025.naacl-long.590/) · [수식 표현](https://github.com/MLPgroup/E-Gen/tree/5109b466f3e1cf42f53ccd8a3c0995ca333eb899) · [인코더](https://github.com/hongbozheng/transformer/blob/ce492a4be79999bae5e6cde079aa215255c8e461/models/transformer.py) | 수학적으로 동등한 식을 가깝게 모으는 목표와 실제 분류 정확도를 맞히는 목표가 다르다. 평가점에서 비슷한 동작을 보여도 전역 동등식이 되지는 않는다. |

### 논문을 학습표로 만드는 범위

[Bake Off Redux](https://link.springer.com/article/10.1007/s10618-024-01022-1)의 [모델 설정](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/blob/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62/set_bakeoff_classifier.py), [저자별 점수 파일](../../results/12-18/references.csv)을 대응시킨다. [MiniRocket](https://arxiv.org/abs/2012.08791), [MultiRocket](https://arxiv.org/abs/2102.00457), [Hydra](https://arxiv.org/abs/2203.13652), [QUANT](https://arxiv.org/abs/2308.00928), [WEASEL 2.0](https://arxiv.org/abs/2301.10194), [InceptionTime](https://arxiv.org/abs/1909.04939)의 원문 및 비교 연구의 계열 설명을 대조했다. 이름과 점수를 분리해 연산 특성을 먼저 고정한다.

검토한 선행 연구의 공개 표에서 아래의 동일 수식 라이브러리·출처 차단·분할로 순위를 매긴 공통 리더보드는 찾지 못했다. 후속 연구·정정 검색에서도 기존 접근의 우위가 이 조건에서 확립됐다는 근거를 찾지 못했다. 따라서 성능 예측 일반론이나 모델 추천의 세계 최초를 주장할 근거가 없다. 차별점을 검증할 단위는 새로운 연산 계열에서 정확도와 추가 이득을 얼마나 보존하는지다.
