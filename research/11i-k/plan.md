# 11I–11K · 데이터만 보고 유망한 수식을 먼저 고를 수 있을까?

[11H에서 출발](../11d-h/transfer.md) · [분류기 추천 선행 연구](https://www.sciencedirect.com/science/article/pii/S0031320322001522)

이전 실험에서 공분산 세 표현을 조합하자 두 과제에서 전체 탐색과 같은 정확도를 더 적은 시간에 얻었다. 다른 신호를 받으면 어떤 연산을 생략할지 훈련 자료로 미리 정한다. 핵심은 예측에 든 시간과 선택 실수를 모두 포함하는 것이다.

| 단계 | 실행 전 결정 |
|---|---|
| 11I | 과거 시계열 과제의 훈련 자료에서 분포, 파형, 주파수, 채널 사이 관계와 클래스 구분 정도를 소규모로 요약한다. 훈련에서만 계산한 수식별 삭제 오차를 예측하는 메타 모델을 학습한다. 과제군 전체를 빼고 검증하며 하나의 고정 순위와 비교한다. |
| 11J | 예측한 순위에서 일부 표현만 실제로 계산한다. 과거 과제로만 선택 개수를 정한다. 고정 추천·데이터별 추천·11F 전체 탐색을 비교하고 최종 규칙을 공개한 뒤 새 과제를 연다. |
| 11K | 아래 20종의 기본 분할을 고정한다. 선택·표현·학습·예측에 걸린 시간과 정확도, 실제 사용 수식 수를 함께 남긴다. 최고점 후보는 자료 버전과 추가 문헌을 확인한다. |

## 새 과제 사전 목록

| 다변량 | 단변량 |
|---|---|
| IRDS-EFL | BirdChicken |
| IRDS-STL | CinCECGTorso |
| KIMORE-Sq-C | Computers |
| KINECAL-3WFV | DistalPhalanxOutlineAgeGroup |
| UIPRMD-HS-C | EOGHorizontalSignal |
| UIPRMD-SASLR-C | Fungi |
| UIPRMD-STS-C | Lightning2 |
| BoneIntensitiesAgeGroup | RefrigerationDevices |
| BeijingPM10Quality_disc_nmv | ToeSegmentation2 |
| AsphaltRegularityCoordinates_eq | WordSynonyms |

기존 MRS의 실측 학습·평가 파일과 다른 과제명을 택했다. 관련 데이터나 과거 논문 결과표에 나온 이름이 있을 수 있다. 개발 자료 중 같은 원천은 해당 평가에 대한 학습에서 제외한다. 파일 확보 중에는 크기·형식·해시만 검토한다. 신호에 결측이 남으면 채널 내 선형 보간하고 전체가 결측이면 0으로 둔다. 오류와 제외 사유를 남기고 결과에 따라 과제를 교체하지 않는다.

## 판단 기준

- 사전 주 지표는 20종 과제별 동일 비중 정확도 차이와 전체 탐색 시간 / 추천 방식 시간의 과제별 중앙값이다. 11F 대비 평균 손실 1%p 이내, 중앙 속도 2배 이상을 공동 목표로 둔다. 고정 추천과의 비교로 데이터별 예측의 효과를 분리한다. 같은 계열을 묶어 10,000회 재표집한 95% 구간도 제시한다.
- 동일 컴퓨터의 단일 CPU 수치 스레드, 같은 훈련·시험 입력, 원시 자료 읽기 제외, 이전 계산 캐시 미사용으로 측정한다. 이전의 ButtonPress와 Heartbeat 고정식 비교도 순서를 바꿔 3회 측정한다. 오프라인 메타 학습과 과제별 비용을 구분한다.
- 정확도는 [Multiverse](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse) 32개와 [Bake Off](https://github.com/time-series-machine-learning/tsc-bakeoff-2024) 기존 8개 방법의 유효한 0번 분할과 비교한다. 계산한 과제마다 공개 유효 방법 수와 가장 높은 점수를 공개한다. 이름이 다른 가공판, 동점, 사후 진단은 별도 표시한다. 공식 표를 넘었다는 주장과 모든 논문을 통틀어 세계 최고라는 주장을 구분한다.
- 첫 평가를 마친 뒤 그 결과로 모델을 바꾼다면 해당 자료는 개발용으로 전환한다. 성능과 속도 기록을 분리해 저장한다.
