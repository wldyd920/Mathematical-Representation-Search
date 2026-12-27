# 12.0 · 수식을 추가할 가치가 있는지 미리 알 수 있을까?

[진행표](README.md) · [사전 계획](12-plan.md) · 조사일 2026-12-28 KST

11K가 예측한 것은 한 계열이 단독으로 얼마나 좋은가였다. 이미 좋은 두 계열을 골랐다면 셋째가 같은 실수를 반복하는지, 다른 사례를 고치는지가 중요하다. 서로 다른 표현이 오히려 방해할 수도 있다.

| 확인한 근거 | 이번 설계에 주는 제약 |
|---|---|
| [ExploreKit 원문](https://people.eecs.berkeley.edu/~dawnsong/papers/icdm-2016.pdf), [OpenFE 원문](https://proceedings.mlr.press/v202/zhang23ay.html)과 [구현](https://github.com/IIIS-Li-Group/OpenFE/blob/3e3bdf9f5b972e214e018c22f6f9f456a47b416e/openfe/openfe.py) | 후보 유용성 예측과 기준 모델의 미설명 신호로 특징을 고르는 선례가 있다. 단계적 선별, 단독 성능, 싸게 정한 고정 묶음과 비교한다. |
| [SCOPE-FE](https://arxiv.org/abs/2604.27025), [Q(D)O-ES](https://proceedings.mlr.press/v224/purucker23b.html) | 연산·쌍 후보를 줄이거나 다양성을 쓰는 연구가 있다. 표 데이터의 생성 비용, 이미 훈련된 예측기의 조합, 새 시계열 수식을 훈련하기 전의 비용은 다르다. |
| [Hydra + Quant 분석](https://arxiv.org/abs/2512.06666), [보완성 계산 코드](https://github.com/urav06/research/blob/822722cdd53f5bfb1e81fe51211bbb207e858852/experiments/m3/complementarity.py) | 정답을 아는 선택기가 가능한 이득을 실현하기 어렵다. 예측 선택의 상한과 특징 결합의 상한도 다르다. 이 연구에서 가장 좋은 조합은 고정한 220개에만 해당한다. |
| [CKA](https://proceedings.mlr.press/v97/kornblith19a.html), [푸앵카레 임베딩](https://arxiv.org/abs/1705.08039) | 표현 간 유사도와 계층은 따로 측정한다. 다양성만의 효과, 잔차와의 관련성, 평면·쌍곡 거리의 효과를 분리한다. 쌍곡 구조의 우월성을 전제하지 않는다. |
| [SelF-Rocket 원문](https://arxiv.org/abs/2409.01115), [저자 자료](https://github.com/ANR-MYEL/SelF-Rocket/tree/0c7d18c791181a9b8817d420711b148eaf395cf7/results), [기존 추출값](../../results/cycle2/effects.csv) | 같은 풀링 15개를 대응시킬 수 있는 실험에서만 논문 사전정보를 정량 비교한다. 원문 30분할 평균을 다른 조합의 개별 관측치로 복제하지 않는다. |
| [벤치마크 재검토](https://arxiv.org/abs/2503.20264) | 시간 순서가 없어도 풀리는 과제가 있다. 수식이 중요해 보이는 이유가 크기·분포 통계인지 검토한다. |

### 근접한 공개 기준과 평가 단위

* 단변량은 [Bake Off Redux](https://link.springer.com/article/10.1007/s10618-024-01022-1)의 [실행 코드와 결과](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/tree/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62)뿐 아니라 [TIGER](https://arxiv.org/abs/2610.06156)의 [점수 파일](https://github.com/johannfaouzi/TIGER/tree/1a48aacfdade93fa6b30b90d6f3a40b0dd1762c8/comparisons)도 확인했다. TIGER는 142종 30회 비교에서 강한 최근 사전논문이다. KG-MTP는 이 저장소에서 재현한 값이다. 0번만 원래 분할이고 1~29번은 재분할이다. 개발에 쓴 20종의 재분할은 독립 20종이 더 생긴 것이 아니다.
* 다변량은 [Multiverse 원문](https://arxiv.org/abs/2603.20352), [저장소와 순위표](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a), [결과 수집 코드](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/multiverse/experiments/ingest.py)를 대조했다. 65종 핵심 목록, 전 과제, 결측 없는 공통 행의 평균 순위는 다른 지표다. [후속 상태 공간 접근](https://arxiv.org/abs/2605.27406) 등 별도 실험의 일치 조건은 기록 후보마다 다시 확인한다.
* [공식 아카이브](https://github.com/time-series-machine-learning/tsml-repo/tree/bf70850fffa51f47f77ccd8755cfb83107a74c85)에서 제공하는 동일 이름·버전·전처리 분할이 기준이다. 데이터 재배포 없이 파일 버전, 체크섬과 실행 절차만 남긴다. 정정·이견 검색에서 위 방법 모두를 같은 비교표로 통합한 확정 순위는 찾지 못했다. 사전논문과 공개 코드 버전은 갱신될 수 있다.

**독창성의 범위**는 정답을 보지 않고, 선택한 연산의 잔차와 싸게 근사한 후보의 표현만으로 실제 추가 이득을 예측하는 조합이 독립 데이터에서 얼마나 도움이 되는지다. 개별 원리의 최초성, 시계열 이외의 일반화, 세계 최고 성능은 별도로 입증해야 한다.
