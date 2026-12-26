# 04.1 · 논문별 판정과 원문

[04 개요](README.md) · [다음 글 · 수식과 실험](examples.md) · [논문별 집계](../../results/phase04/counts.csv)

출발점은 [01단계의 논문 근거 분류](../01-foundations/knowledge-extraction.md)다. 주제와 버전 선택은 [실행 전 계획](protocol.md)에 남겼다. 각 논문에서 수식과 연결할 수 있는 블록을 골랐다. 논문 전체의 비교를 전수 조사한 자료는 아니다. 숫자는 직접 비교, 묶음 비교, 배경 근거, 보류 순이다.

| 원문과 표 | 직접 | 묶음 | 배경 | 보류 | 선정한 변경 |
|---|---:|---:|---:|---:|---|
| [Searching for Activation Functions · 표 4·5](https://arxiv.org/pdf/1710.05941v2#page=7) | 0 | 0 | 18 | 0 | ReLU → Softplus, GELU, Swish-1 |
| [Mish · 표 1·2](https://arxiv.org/pdf/1908.08681v3#page=7) | 15 | 0 | 0 | 0 | CIFAR-10에서 활성화 함수 교체 |
| [GLU Variants Improve Transformer · 표 1](https://arxiv.org/pdf/2002.05202v1#page=2) | 8 | 4 | 0 | 0 | C4의 일반 FFN과 게이트 FFN |
| [Activate or Not · 개정판 표 2](https://arxiv.org/pdf/2009.04759v2#page=6) | 0 | 6 | 0 | 4 | ReLU → meta-ACON |
| [Saturated Non-Monotonic Activation Functions · 표 1](https://arxiv.org/pdf/2305.07537v2#page=5) | 12 | 0 | 10 | 2 | 포화 형태로 변경, Swish 수렴 여부 |
| [Expanded Gating Ranges · 표 2](https://arxiv.org/pdf/2405.20768v1#page=6) | 0 | 0 | 3 | 0 | GELU → xGELU |
| [Revisiting Long-term Time Series Forecasting · 표 1](https://arxiv.org/pdf/2305.10721v2#page=5) | 0 | 8 | 0 | 0 | PatchTST → RLinear 또는 무작위 추출기 고정 |
| [On the Role of Reversible Instance Normalization · 표 5·6](https://arxiv.org/pdf/2603.11869v1#page=16) 및 [9·10](https://arxiv.org/pdf/2603.11869v1#page=17) | 48 | 0 | 0 | 0 | RevIN에서 손실을 계산하는 공간 변경 |

## 어떤 근거로 분류했나

**활성화 함수**

- Swish 논문은 CIFAR에서 5회 중앙값과 모델별 공통 설정을 보고했다. 선택한 표에 평가 분할을 확정할 근거가 부족했다. β가 1인 Swish-1은 SiLU와 같은 식으로 표시하고 학습 가능한 β와 구별했다. [§5.2](https://arxiv.org/pdf/1710.05941v2#page=7)
- Mish의 [§4.1](https://arxiv.org/pdf/1908.08681v3#page=6)은 SqueezeNet에서 Adam으로 50에포크씩 23회 반복했다. 기준 ReLU와 Mish, GELU, SoftPlus, TanH를 연결했다. [§4.2](https://arxiv.org/pdf/1908.08681v3#page=7)는 11개 모델에서 ReLU와 Mish를 비교하고 나머지 설정을 고정했다고 명시했다. 이 11개에 표 1의 반복 수를 복사하지 않았다. 표 1은 첫 점검 후 조건이 상세한 자료로 추가했다.
- 포화 함수 논문에서 [식 2와 식 4](https://arxiv.org/pdf/2305.07537v2#page=3)의 세 쌍을 비교했다. 공통 학습률 일정과 실험 본문에 함께 나온 MobileNet, MobileNet V2, VGG-11, VGG-13만 직접 후보에 넣었다. 종료 에포크와 ±의 정의는 확인되지 않았다. 표에만 더 나온 두 모델의 비교 6개와 β 설정이 불충분한 Swish 수치 4개는 배경이다. [표 1 각주](https://arxiv.org/pdf/2305.07537v2#page=5)의 대시 2개는 미수렴이다.

**게이트와 모델 구조**

- GLU 논문 [식 2·3·6](https://arxiv.org/pdf/2002.05202v1#page=2)과 [§3.2](https://arxiv.org/pdf/2002.05202v1#page=3)를 연결했다. 같은 폭의 일반 FFN 내부 또는 게이트 FFN 내부 변화만 직접 후보로 두었다. 두 구조 사이를 건너면 행렬을 추가하면서 은닉 폭을 3072에서 2048로 줄인다. 연산량을 맞춰도 개입이 두 가지다.
- ACON은 [첫 버전 표 3](https://arxiv.org/pdf/2009.04759v1#page=6)과 [개정판 표 2](https://arxiv.org/pdf/2009.04759v2#page=6)를 모델·배율로 대조했다. 모듈 추가에 따라 파라미터 수가 바뀐다. 두 버전이 일치한 비교도 묶음 용도로만 유지한다. 평가 이미지 크기는 확인했고 구체적인 분할 식별자는 비웠다.
- xGELU는 [식 6의 변형](https://arxiv.org/pdf/2405.20768v1#page=4)으로 게이트의 범위를 바꾼다. 모델 깊이와 [실험 예산](https://arxiv.org/pdf/2405.20768v1#page=10)을 맞출 수 있지만 기록된 퍼플렉시티가 어느 분할의 값인지 불분명해 배경 자료로 두었다.

**시계열**

- 선형 예측 논문의 [표 1](https://arxiv.org/pdf/2305.10721v2#page=5)은 입력과 예측 길이가 모두 336인 ETT 4종이다. [알고리즘 1](https://arxiv.org/pdf/2305.10721v2#page=17)의 RLinear는 정규화와 예측 구조를 함께 바꾼다. 추출기 고정도 무작위 가중치와 훈련 대상이 함께 달라진다. arXiv 목록의 Linear와 v2 PDF 제목의 Affine은 같은 식별자로 묶었다.
- 정규화 논문은 [§4.1](https://arxiv.org/pdf/2603.11869v1#page=4)과 [부록 C](https://arxiv.org/pdf/2603.11869v1#page=11)를 기준으로 실제 자료 3종, 관측·예측 길이 4가지, 모델 2개, 평가 분할 2개를 연결했다. 두 모델의 공통 설정은 부록 G 전체를 설명하는 부록 C를 따랐다. 길이 504→168·504에서 배치는 64이며 이때 Traffic만 1회다. 나머지는 5회다. 학습 가능한 아핀 계수가 없는 열끼리만 비교했고 합성 자료와 nMSE 표는 제외했다.

[PDF 버전 및 해시](../../results/phase04/papers.csv) · [표의 원문 위치](../../results/phase04/cells.csv) · [개정 이력 대조](../../results/phase04/duplicates.csv)
