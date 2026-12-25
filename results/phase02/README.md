# 02단계 실험 결과표

[연구 홈](../../research/02-mathematical-representation/README.md) · [2.6 상세 분석](../../research/02-mathematical-representation/06-latent-operations/README.md) · [재현 명령](../../src/phase02/README.md)

29개 CSV, 총 12,459행이다. 집계 수준이 서로 달라 행 수는 연구 횟수와 다르다. 시간은 열 이름에 단위가 붙어 있다. `median`, `p95`, `worst`는 각각 NRMSE 중앙값, 95백분위, 최댓값이다. `within1`, `within5`는 오차 1%·5% 이내 비율이고 `top1`과 함께 0~1 범위로 저장했다. `method`, `model`, `suite`는 각 보고서에서 정의한다. `invariance.csv`의 빈칸은 해당 방법에 가중치 학습이 없음을 뜻한다.

| 파일 | 기록 |
|---|---|
| [structure.csv](structure.csv) | 캐시와 구조 공유 |
| [memory.csv](memory.csv) | 추적 메모리 |
| [geometry.csv](geometry.csv) | 기하 거리와 차원 |
| [dag.csv](dag.csv) | 부모에서 부분식 찾기 |
| [behavior.csv](behavior.csv) | 수치·미분 특징 |
| [alignment.csv](alignment.csv) | 기호 대조 학습 |
| [invariance.csv](invariance.csv) | 자식 순서·부분식·가중치 |
| [learning.csv](learning.csv) | 모델 규모, 시간, 검증 손실 |
| [neural.csv](neural.csv) | 세 신경망의 독립 시험 |
| [spectral.csv](spectral.csv) | 고정 수치 표현 |
| [identification.csv](identification.csv) | 미분·적분 행렬의 식별 |
| [laws.csv](laws.csv) | 대수적 제약과 순서 |
| [resolution.csv](resolution.csv) | 다중 해상도 선택 |
| [operator_transfer.csv](operator_transfer.csv) | 점별 연산의 예시 수 |
| [unseen_operators.csv](unseen_operators.csv) | 시연 분포와 잡음 민감도 |
| [selection.csv](selection.csv) | 연산자 차수 선택 |
| [routing.csv](routing.csv) | 점별·전체 경로 선택 |
| [hybrid.csv](hybrid.csv) | 점별 응답과 혼합의 공동 적합 |
| [interaction_tasks.csv](interaction_tasks.csv) | 마지막 시험의 실제 계수 |
| [interaction.csv](interaction.csv) | 세 유형의 연산별 대조 |
| [rollout.csv](rollout.csv) | 1~50회 연속 합성 |
| [deferred.csv](deferred.csv) | 저장량을 맞춘 비교 |
| [replication.csv](replication.csv) | 위상 변경 재검증과 전체 시간 |
| [paired.csv](paired.csv) | 재검증 개별 오차 |
| [timing.csv](timing.csv) | 벡터 준비와 재사용 비용 |
| [reconstruction.csv](reconstruction.csv) | 제한 문법에서 역변환 |
| [inverse_audit.csv](inverse_audit.csv) | 원래 1만 개 밖의 조합별 복원 집계 |
| [search.csv](search.csv) | 24개 프로그램 중 선택 |
| [nguyen.csv](nguyen.csv) | 공개 수식 12종의 보간 |

![서로 다른 연산 학습과 함수 합성의 결과](summary.png)
