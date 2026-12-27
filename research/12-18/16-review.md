# 16 · 손실 함수와 최적화 규칙에 관해 이미 알려진 것

[전체](README.md) · 2026-12-28 KST

| 분야 | 논문 및 코드 | 이번 검증에서 중요한 점 |
|---|---|---|
| 손실의 수식화 | [TaylorGLO](https://arxiv.org/abs/2002.00059)와 [저자 구현](https://github.com/cognizant-ai-labs/TaylorGLO/tree/28d54297f2fd2a4dbcecf1c25d4da1f94b7ba749), [AutoLoss-Zero](https://arxiv.org/abs/2103.14026), [기호 손실 메타학습](https://arxiv.org/abs/2209.08907)과 [실행 트리](https://github.com/Decadz/Evolved-Model-Agnostic-Loss/blob/9e09e900a3fee977bf2f6215c88406885c7d558d/source/representation/gp.py) | 다항식, 연산 트리, 미분 가능한 계수로 손실을 생성한 선례가 있다. 문법이 만드는 함수의 유효성과 실제 미분을 검증한다. |
| 최적화 프로그램 | [AutoML-Zero](https://proceedings.mlr.press/v119/real20a.html)와 [명령 표현](https://github.com/google-research/google-research/blob/b58316bfe718ba898b4a6f332624186b17140061/automl_zero/algorithm.cc), [Lion](https://arxiv.org/abs/2302.06675)과 [저자 코드](https://github.com/google/automl/blob/6a54c8741e7c3265d4547c4f35f47a0391122dc5/lion/lion_pytorch.py) | 파라미터와 누적 상태를 바꾸는 알고리즘도 프로그램으로 탐색할 수 있다. 상태 없는 경사법과 상태를 유지하는 규칙을 구분한다. |
| 최신 생성 연구 | [OPTScientist](https://arxiv.org/abs/2607.20486), [국소 학습 규칙의 기호 발견](https://arxiv.org/abs/2611.12248) | 전자는 트랜스포머 사전학습의 프로그램 탐색, 후자는 층별 학습 규칙을 다룬다. 이 결과를 시계열 커널 분류에서 그대로 기대할 수 없다. |
| 비교 공정성 | [옵티마이저 비교](https://proceedings.mlr.press/v139/schmidt21a.html), [VeLO 재평가](https://proceedings.mlr.press/v239/rezk23a.html), [Celo](https://arxiv.org/abs/2501.12670) | 튜닝을 허용하는 정도와 계산 예산이 평가에 영향을 준다. 학습률 하나의 Adam과 비교해 일반적 우위를 선언할 수 없다. |
| 강한 대조 | [Adam 원 논문](https://arxiv.org/abs/1412.6980), [Optax](https://github.com/google-deepmind/optax/blob/ca1031f592deb4cd8ba51fe73c880c1965e1cb7e/optax/_src/alias.py), [커널 조기 종료](https://arxiv.org/abs/1306.3574), [시계열 분류 비교 자료](15-review.md) | 일찍 멈추는 자체가 규제다. 정확히 푼 릿지, 같은 횟수의 경사법, 조정 기회를 준 Adam을 나란히 둔다. |

정정·재평가와 원자료를 대조한 범위에서, 같은 150개 개발 과제와 고정한 커널 위에 손실 및 갱신 프로그램을 각각 바꿔 비교하는 세계 공통 순위는 확인되지 않았다. 이번 질문은 **동일한 탐색 횟수에서 손실과 갱신을 함께 만드는 것이 통상적인 튜닝이나 한쪽 생성보다 나은가**다. 여기서 승리해도 독립적인 세계 기록 입증은 별도다.
