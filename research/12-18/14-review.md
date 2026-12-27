# 14 · 생성할 식의 범위와 선행 연구

[전체](README.md) · [사전 계획](14-plan.md) · 조사일 2026-12-28 KST

12·13단계의 소표본 실험은 수식 일부를 실제로 계산할 가치가 있음을 시사했다. 다음 질문은 **현재 분류기가 충분히 읽지 못하는 파형을 나타내는 새 식을 데이터에서 만들 수 있는가**다.

| 분야와 원자료 | 검증에 반영한 내용 |
|---|---|
| [자동 특징 공학 비교](https://arxiv.org/abs/2308.01071)와 [평가 코드](https://github.com/aurelien-renault/Automatic-Feature-Engineering-for-TSC/blob/7f99b521fd823136b4b28b17839ce222a4bee9a0/python/evaluator.py), [EvoTSC](https://arxiv.org/abs/2604.25499) | 시계열 변환을 자동으로 조합하고 프로그램으로 특징을 생성하는 선례가 있다. EvoTSC는 86개 UCR 과제를 사용했다. 동일한 자료·예산의 직접 재현을 확인하지 못해 수치를 섞지 않는다. |
| [CSP의 시공간 확장](https://doc.ml.tu-berlin.de/bbci/publications/LemBlaCurMue05.pdf), [SPoC 원문](https://pure.mpg.de/rest/items/item_2434502_4/component/file_2621214/content) · [서지](https://pubmed.ncbi.nlm.nih.gov/23954727/) · [MNE 가중 공분산 구현](https://github.com/mne-tools/mne-python/blob/ed8dd59d337f3cfe2dfe6d5599ff19e4a7ea57ed/mne/decoding/_covs_ged.py) | 연속 목표와 신호 에너지의 관계를 일반화 고유값 문제로 푸는 핵심 수식이 이미 존재한다. 이 연구는 이를 여러 시차와 이전 모델의 훈련 삭제 잔차에 연결한다. 원 방법의 재현이나 고유값 공식의 발명을 주장하지 않는다. |
| [MiniRocket](https://github.com/angus924/minirocket/blob/0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6/code/minirocket.py), [MultiRocket](https://arxiv.org/abs/2102.00457), [Hydra](https://github.com/angus924/hydra/blob/144bb7aa3186654042f00f36b078370c620acb06/code/hydra.py), [QUANT](https://github.com/angus924/quant/blob/f3907f7e531b6a304e3c54310869a0023a9e0fd6/code/quant.py), [KG-MTP](https://www.sciencedirect.com/science/article/pii/S0957417425023115) | 고정 필터, 차분, 변환별 풀링, 경쟁·구간 통계가 강하다. 같은 수의 후보, 같은 출력 차원과 같은 분류기 아래에서 연산 효과를 분리한다. |
| [SelF-Rocket](https://arxiv.org/abs/2409.01115), [S-Rocket](https://arxiv.org/abs/2203.03445) | 입력·풀링·커널 선택 자체로도 성능이 바뀐다. 더 많이 검색한 개선과 수식 생성의 이득을 분리한다. |

### 현재 성능 비교의 한계

[CADENCE](https://arxiv.org/abs/2609.35929)의 [실행 코드](https://github.com/onisa-jr/CADENCE/blob/5a6a4109c627c3ecbd05c5a3f6940377d1e6e2d7/evaluate.py)는 원분할과 재분할을 구분한다. [MASHT](https://arxiv.org/abs/2607.19234)의 [구현 및 공개 표](https://github.com/joschac/masht/tree/df5314b7d55dc7199e669c18be5f7e19b5496230/results), [TIGER](https://arxiv.org/abs/2610.06156)도 최신 비교 후보에 포함했다. 109종·112종·142종의 평균은 과제와 재분할이 다르므로 숫자 크기로 순위를 매기지 않는다.

선행 연구의 정정·후속 자료와 저자 구현을 대조한 범위에서는 같은 잔차·시차·후보 문법과 같은 출처 차단을 쓰는 표준 순위는 확인되지 않았다. 직접적인 기여는 현재 분류기가 남긴 오차로 시차 필터를 설계하면 추가적인 분별력이 생기는지 대조 실험으로 확인하는 데 있다.
