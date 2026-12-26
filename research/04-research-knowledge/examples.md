# 04.2 · 수식의 효과가 뒤집힌 사례

[04 개요](README.md) · [논문별 판정](sources.md) · [검증과 한계](audit.md) · [조건별 대조표](../../results/phase04/context_changes.csv)

## 훈련 기간이 달라지면

같은 C4 과제에서 일반 FFN의 ReLU를 GELU로 바꿨다. 입력 $X$와 두 가중치 행렬 $W_1,W_2$의 배치는 같다.

$$
\operatorname{ReLU}(XW_1)W_2 \quad\longrightarrow\quad
\operatorname{GELU}(XW_1)W_2
$$

로그 퍼플렉시티는 작을수록 좋다. 아래 개선량은 기준값에서 변경값을 뺀 값이다.

| 훈련 횟수 | ReLU | GELU | 개선량 | 해석 |
|---|---:|---:|---:|---|
| 65,536스텝 | 1.997 | 1.983 | +0.014 | GELU 쪽이 낮다. |
| 524,288스텝 | 1.677 | 1.679 | −0.002 | ReLU 쪽이 근소하게 낮다. |

[GLU 논문 표 1](https://arxiv.org/pdf/2002.05202v1#page=2)의 일반 FFN에서 SiLU로 바꾼 결과도 +0.003에서 −0.006으로 바뀌었다. 반면 게이트 블록 안에서 ReGLU를 GEGLU로 바꾸면 +0.011과 +0.012였다. 게이트 블록은 두 경로의 출력을 곱한다.

$$
\left(\operatorname{GELU}(XW)\odot XV\right)W_2
$$

[실험 설명](https://arxiv.org/pdf/2002.05202v1#page=3)에서 짧은 훈련은 4회 반복했고 긴 훈련은 같은 수준의 변동 정보가 없다. 여기서 확인된 것은 **보고된 점수의 방향 전환**이다. 작은 차이가 안정적으로 재현되거나 훈련 시간만이 원인이라고 결론 내릴 수 없다.

## 모델이 달라지면

[RevIN 연구](https://arxiv.org/pdf/2603.11869v1#page=4)에서는 관측 구간의 평균과 표준편차로 입력을 정규화한다. 두 조건 모두 같은 정규화를 적용한다. 바뀌는 것은 훈련 중 오차를 계산하는 위치다.

$$
L_{\text{raw}}=\operatorname{mean}\big((\hat y-y)^2\big)
$$

$$
L_{\text{norm}}=\operatorname{mean}\left(
\left(\frac{\hat y-\mu_X}{s_X}-\frac{y-\mu_X}{s_X}\right)^2\right)
=\operatorname{mean}\left(\frac{(\hat y-y)^2}{s_X^2}\right)
$$

학습 가능한 아핀 변환을 뺀 경우의 이상화한 식이다. 같은 오차라면 변동이 작은 관측 구간일수록 두 번째 손실에서 가중치가 커진다. 실제 구현의 안정화 상수 등은 이 표기로 정하지 않는다. 두 조건의 최종 평가는 원래 단위의 MSE로 통일했다.

Traffic에서 기존 센서의 새 기간을 평가했다. 관측 168개로 다음 24개를 예측한 결과다.

| 모델 | 원래 공간에서 훈련 | 정규화 공간에서 훈련 | 개선량 |
|---|---:|---:|---:|
| [PatchTST · 표 5](https://arxiv.org/pdf/2603.11869v1#page=16) | 8.10 | 8.07 | +0.03 |
| [DLinear · 표 9](https://arxiv.org/pdf/2603.11869v1#page=17) | 13.28 | 13.36 | −0.08 |

모델별로 같은 조건의 변경 전후를 비교하고 두 모델의 방향을 대조했다. 전체 24건에서 개선 방향이 같은 경우는 18건, 방향이 반대인 경우는 4건, 한쪽 이상이 표시 정밀도에서 같은 경우는 2건이었다. 같은 학습 결과에서 여러 분할을 얻을 수 있으므로 독립된 24회 재현으로 해석할 수 없다.

## 수식은 같아 보여도 입력 조건은 다르다

[포화 활성화 함수 논문 식 4](https://arxiv.org/pdf/2305.07537v2#page=3)는 GELU, SiLU, Mish 각각에 $f(x)\mapsto\max(f(x),x)$를 적용한다. 세 새 이름에 공통 연산이 있다. 이를 [수식 목록](../../results/phase04/formulas.csv)에 동일한 외부 연산으로 표시했다.

[Swish-1](https://arxiv.org/pdf/1710.05941v2#page=7)과 SiLU는 $x\sigma(x)$로 합쳤다. $\beta$를 학습하는 $x\sigma(\beta x)$와 구분했다. 일반 FFN과 게이트 FFN에서 내부 함수가 같더라도 전체 수식과 곱셈 경로는 별도로 보존했다. 이 작업은 사람이 표기를 정리한 사례로, 임의의 수식을 자동으로 같은 표현으로 바꾸는 능력을 평가하지 않았다.
