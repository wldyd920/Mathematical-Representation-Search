# MRS 연구 기록과 진행 원칙

**19–25**　[계산 그래프 임베딩, 모델 생성과 실제 결과를 통한 업데이트](19-25/README.md)

**12–18**　[수식의 추가 기여도부터 통합 모델과 독립 검증까지](12-18/README.md) · [전체 연구 계획](overview.md#전체-연구-계획)

**11I–11L**　[수식 추천과 탐색 생략](11i-k/README.md) · [성능 개선 기록 · 정확도, 속도, 메모리](../records/README.md)

[메인](../README.md) · [실험 재현](../src/README.md) · [MRS 실행](../src/graphmrs/README.md) · [17단계 분류기](../src/mrs/README.md) · [10단계 구현](../src/phase10/README.md)

**11D–11H**　[수식 탐색과 결합](11d-h/README.md) · [독립 평가](11d-h/g.md) · [뇌파 분류 검증](11d-h/eye.md) · [입력별 이전 실험](11d-h/h.md)

**응용 연구**　[11B 주가 방향 예측 사전 계획](11b-stocks/plan.md) · [일별·주별 평가](11b-stocks/README.md)

**두 번째 연구 주기**　[04B부터 11C까지 계획과 결과](cycle2/README.md) · [다변량 후속 연구](cycle2/11c-results.md)

## 매 연구에서 지킬 순서

1. **시작 전** · 연구 질문, 이전 결과에서 이어진 이유, 자료와 분할, 대조군, 주 지표·채택 기준, 예상 한계를 사용자에게 설명한다. 계획서를 먼저 GitHub에 올려 점수 확인 이전의 기준을 남긴다.
2. **실행 중** · 시험 자료를 선택에서 격리하고 초기값, 시간, 실패와 제외 사유를 기록한다. 불가피한 예외는 결과 확인 전에 별도 기록한다. 사후 분석은 탐색으로 구분한다.
3. **종료 후** · 실제 성적과 채택·보류·기각 이유를 보고한다. 원문과 재현 코드, 결과표, 반례를 GitHub에 올리고 메인에서 접근할 수 있게 한다.
4. **첨삭** · 숫자와 단위, 비교의 공정성, 링크와 재현성을 다시 점검해 보완한다. 기존 결론이 달라지면 바뀐 원인과 범위를 남긴다. 이어서 진행할 때는 다음 연구의 계획을 새로 공개한다.

연속 진행 요청 범위에서 이 순서를 반복한다. 사용자가 중지 또는 사전 확인을 별도로 요청하면 그 요청을 우선한다.

## 첫 연구 주기의 계획과 결과

| 연구 | 실행 전 기록 | 결과와 판정 |
|---|---|---|
| 01 선행 연구 | [방법](01-foundations/method.md) | [기준과 연구 공백](01-foundations/README.md) |
| 02 수식 표현 | [실험 흐름](02-mathematical-representation/README.md) | [잠재 연산](02-mathematical-representation/06-latent-operations/README.md) |
| 03 데이터 이해 | [계획](03-data-understanding/protocol.md) · [후속](03-data-understanding/followup.md) | [분리도와 정확도 차이](03-data-understanding/README.md) |
| 04 논문 지식 | [계획](04-research-knowledge/protocol.md) | [직접 비교 후보 83쌍](04-research-knowledge/README.md) |
| 05 성능 예측 | [계획](05-prediction/protocol.md) | [논문 추가 이점 미확인](05-prediction/README.md) |
| 06 수식 탐색 | [계획](06-formula-search/protocol.md) | [실측을 이용한 탐색](06-formula-search/README.md) |
| 07 모델 구조 | [계획](07-architecture/protocol.md) | [구조 우선 선택의 한계](07-architecture/README.md) |
| 08 학습 규칙 | [계획](08-learning-rules/protocol.md) | [평활화 비교](08-learning-rules/README.md) |
| 09 역설계 | [계획](09-inverse-design/protocol.md) | [정밀 역설계 보류](09-inverse-design/README.md) |
| 10 통합 설계 | [계획](10-integration/protocol.md) | [분류기 저장·재사용](10-integration/README.md) |
| 11 독립 평가 | [계획](11-independent-evaluation/protocol.md) · [예외](11-independent-evaluation/input-check.md) | [새 신호 12종](11-independent-evaluation/README.md) · [주가](11-independent-evaluation/stock.md) |
| 11B 이웃 패턴 | [계획](11b-local-operators/protocol.md) | [추가 독립 12종](11b-local-operators/README.md) |
