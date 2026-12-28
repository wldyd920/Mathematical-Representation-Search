# 25 · 어느 공개 성적과 비교할 수 있을까?

[평가 기준](25-plan.md) · [외부 검증 기준](25-reference-plan.md) · [선행 연구](19.md) · 2026-12-29 KST 재점검

### 기본 분할과 최고점

| 자료 | 확인한 정보 | 비교 방법 |
|---|---|---|
| [Multiverse 논문](https://arxiv.org/abs/2603.20352) · [32개 방법의 공개표](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse) | [공식 규약](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/docs/evaluation.md)에서 0번은 제공된 분할 | 같은 이름·원래 시험 행 수와 맞는 정확도 중 최고값을 집계한다. |
| [문헌 결과](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/published_results)와 EEG 등 119개 파일, [Masht](https://github.com/joschac/masht/tree/df5314b7d55dc7199e669c18be5f7e19b5496230), [TS-ICL v2](https://github.com/edf-lab/ts-icl/tree/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/uea/reference) | 이 파일들에서 정확한 과제명으로 추가 검색된 것은 보조 PhonemeSpectra였다. | 여러 분할의 평균은 0번 분할 점수와 합치지 않는다. 이름 검색에는 별칭이 빠질 수 있다. |
| [MONSTER 공식 저장소](https://github.com/Navidfoumani/monster/tree/accc5b53d74ae5aa23b0e84de95550252ef1e982) · [분할 로더](https://github.com/Navidfoumani/monster/blob/accc5b53d74ae5aa23b0e84de95550252ef1e982/src/data_loader.py) | 5개 원천에서 0번 분할의 입력과 라벨을 대조한다. [성적표](https://github.com/Navidfoumani/monster/blob/accc5b53d74ae5aa23b0e84de95550252ef1e982/monster_final_results.xlsx)에 0~4번이 별도로 존재한다. | [일부 방법의 두 정확도 지표가 양립하기 어렵다는 보고](https://github.com/Navidfoumani/monster/issues/3)가 미해결이다. 원시 예측을 검산하지 못한 표로 기록을 판정하지 않는다. |
| [The Meta-Learning Gap, 표 2](https://arxiv.org/pdf/2512.06666#page=15) · [원래 예측 파일](https://github.com/urav06/research/tree/822722cdd53f5bfb1e81fe51211bbb207e858852/experiments/results/benchmark_raw_data) | FordChallenge, Tiselac, USCActivity가 겹친다. | 0번 시험부에서 공개 예측으로 점수를 재계산하고 단일 추천·추가 학습·앙상블을 구별한다. |
| [SCALE](https://arxiv.org/abs/2609.00093) · [구현](https://github.com/LinGinQiu/SCALE/tree/0e6b0b8ec14f83425f9962d4b8888a8940aa89f0) | CrowdSourced 등 불균형 분류를 다룬다. | 균형 정확도와 전체 정확도의 순위를 섞지 않는다. |

[153개 파일 목록과 SHA-256](../../results/19-25/25/reference_index.csv) · [공개값 대조](../../src/graphmrs/references25.py) · [MONSTER 원본 비교](../../src/graphmrs/monster25.py)

일부 대형 자료에서 [aeon의 메모리·정수 범위 문제](https://github.com/aeon-toolkit/aeon/issues/3737)가 보고됐다. 해당 이슈는 닫힌 상태다. 이력이 있다고 해서 모든 누락의 원인을 확인한 것은 아니다. 결측 점수는 패배·0점으로 세지 않는다. 공개 최고점은 서로 다른 모델의 **과제별 최댓값**이며 하나의 시스템이 달성한 평균과 다르다.

### 같은 이름이나 비슷한 이름에 대한 확인

- 개발 자료의 [FordA와 FordB](https://www.timeseriesclassification.com/description.php?Dataset=FordA)는 엔진 소음 진단이다. [FordChallenge](https://huggingface.co/datasets/monster-monash/FordChallenge)는 운전자 주의 상태 판별이다. 이름에 Ford가 공통이지만 원 연구와 관측 대상이 다르다.
- [Phoneme](https://www.timeseriesclassification.com/description.php?Dataset=Phoneme)과 [PhonemeSpectra](https://www.timeseriesclassification.com/description.php?Dataset=PhonemeSpectra)는 같은 음성 연구에서 유래했다. 과거 입력과 수치가 달라도 원자료가 독립이라는 보장이 없어 후자를 보조 결과로만 둔다.
- [원본 식별자와 검증값](../../results/19-25/20/holdout_files.csv)은 파일 18개, 약 3.20 GB다. 원본 분할의 참가자, 인접 위치와 시점의 종속성은 보존한다. 다른 사람·지역·시점으로 전이한 정도를 별도로 추론하지 않는다.

### 독창성과 검증 범위

[MetaD2A](https://github.com/HayeonLee/MetaD2A), [Progressive NAG](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_Progressive_Neural_Architecture_Generation_CVPR_2026_paper.pdf), [DGPO](https://arxiv.org/abs/2602.19261) 등의 데이터 조건부 생성, 유효 구조 생성 및 보상 학습에 선례가 있다. [NATS-Bench](https://github.com/D-X-Y/NATS-Bench/issues)와 [Multiverse](https://github.com/aeon-toolkit/multiverse/issues/33)의 자료·측정 관련 이슈도 재확인했다. 21·24단계의 대조 실험은 이 구현에서 어떤 신호가 작동했는지에 대한 근거다. 동일 조합의 논문을 발견하지 못했다는 것만으로 최초성을 입증할 수 없다.
