# 02 · 수식 표현과 잠재 공간의 연산

[프로젝트 홈](../../README.md) · [01 선행 연구](../01-foundations/README.md) · [목표별 판정](07-evaluation/README.md) · [재현 방법](../../src/phase02/README.md) · [원자료](../../results/phase02/README.md)

**2026-12-26 완료** · 수식 10,000집단 · 연산 학습 100,000쌍 · [03 데이터 이해 결과](../03-data-understanding/README.md)

수식의 표기를 바꿔도 의미를 찾을 수 있을까? 수식을 다시 읽지 않고 벡터 위에서 연산할 수 있을까? **조건을 명시한 수식에서는 둘 다 가능했다.** 다만 같은 벡터가 의미 검색, 연산 실행, 수식 복원을 다 해결하지는 못했다.

## 먼저 볼 결과

| 발견 | 결과가 달라진 조건 |
|---|---|
| [교환 가능한 항의 순서를 통일하니 동치식 검색이 44.04% → 93.38%로 상승](04-alignment/README.md) | 처음 보는 표기와 함수 계열을 동시에 시험했다. 초기 목표는 95%였다. |
| [연산 예시를 보고 배운 곱셈 규칙의 오차가 0.0565%](06-latent-operations/operators.md) | 0.1% 시연 잡음, 현재 위치가 포함된 곱에서의 결과다. 다른 두 위치의 곱은 29.41%였다. |
| [같은 112개 숫자에 연산 순서를 남기자 10회 합성 통과가 191개 → 384개](06-latent-operations/composition.md) | 384개 진동 증가 사례, 오차 5% 기준. 시간이 더 들었고 강한 진동에서는 모두 실패했다. |

표의 오차는 복원한 함수 출력의 정규화 오차다. 머신러닝 모델의 분류 정확도와는 별개다.

## 연구 트리

| 하위 연구 | 질문 | 판단 |
|---|---|---|
| [2.1 · 수식 구조](01-structure/README.md) | 동일 계산을 공유하면 효율적인가? | 입력이 클 때 유리 |
| [2.2 · 기하 공간](02-geometry/README.md) | 푸앵카레가 적합한가? | 부분식 검색에서 이점 |
| [2.3 · 함수 동작](03-functional/README.md) | 미분을 함께 담으면 좋은가? | 관측 위치 수와 저장량에 따라 다름 |
| [2.4 · 기호와 동작 정렬](04-alignment/README.md) | 학습한 의미가 새 표기에서도 유지되는가? | 규칙으로 순서 통일이 효과적 |
| [2.5 · 혼합 공간](05-mixed-curvature/README.md) | 공간을 결합하면 일관되게 좋은가? | 기본 채택 보류 |
| **[2.6 · 잠재 연산](06-latent-operations/README.md)** | **벡터로 연산하고 새 규칙까지 배울 수 있는가?** | **표현 가능한 범위에서 성공** |
| [2.7 · 통합 평가](07-evaluation/README.md) | 어떤 목표를 달성했고 무엇이 남았나? | 범용성·가속 미해결 |

**2.6 상세 연구** · [산술과 미적분](06-latent-operations/arithmetic.md) → [연산자의 학습](06-latent-operations/operators.md) → [연속 합성](06-latent-operations/composition.md) → [복원·탐색·비용](06-latent-operations/recovery.md)

![잠재 연산 실험 결과](../../results/phase02/summary.png)

[최초 평가 계획](protocol.md) · [후속 가설과 대조군](follow-up.md) · [입출력 검산](../../src/phase02/audit.py)
