# 25 · 어느 공개 성적과 비교할 수 있을까?

[평가 기준](25-plan.md) · [외부 검증 기준](25-reference-plan.md) · [선행 연구](19.md) · 2026-12-29 KST 재점검

### 기본 분할과 최고점

| 자료 | 확인한 정보 | 비교 방법 |
|---|---|---|
| [Multiverse 논문](https://arxiv.org/abs/2603.20352) · [32개 방법의 공개표](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse) | [공식 규약](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/docs/evaluation.md)에서 0번은 제공된 분할 | 같은 이름·원래 시험 행 수와 맞는 정확도 중 최고값을 집계한다. |
| [문헌 결과](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/published_results)와 EEG 등 119개 파일, [Masht](https://github.com/joschac/masht/tree/df5314b7d55dc7199e669c18be5f7e19b5496230), [TS-ICL v2](https://github.com/edf-lab/ts-icl/tree/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/uea/reference) | 이 파일들에서 정확한 과제명으로 추가 검색된 것은 보조 PhonemeSpectra였다. | 여러 분할의 평균은 0번 분할 점수와 합치지 않는다. 이름 검색에는 별칭이 빠질 수 있다. |
| [MONSTER 공식 저장소](https://github.com/Navidfoumani/monster/tree/accc5b53d74ae5aa23b0e84de95550252ef1e982) · [분할 로더](https://github.com/Navidfoumani/monster/blob/accc5b53d74ae5aa23b0e84de95550252ef1e982/src/data_loader.py) | 5개 원천에서 0번 분할의 입력과 라벨을 대조했다. [성적표](https://github.com/Navidfoumani/monster/blob/accc5b53d74ae5aa23b0e84de95550252ef1e982/monster_final_results.xlsx)에 0~4번이 별도로 존재한다. | [일부 방법의 두 정확도 지표가 양립하기 어렵다는 보고](https://github.com/Navidfoumani/monster/issues/3)가 미해결이다. 원시 예측을 검산하지 못한 표로 기록을 판정하지 않는다. |
| [The Meta-Learning Gap, 표 2](https://arxiv.org/pdf/2512.06666#page=15) · [원래 예측 파일](https://github.com/urav06/research/tree/822722cdd53f5bfb1e81fe51211bbb207e858852/experiments/results/benchmark_raw_data) | FordChallenge, Tiselac, USCActivity가 겹친다. | 0번 시험부에서 공개 예측으로 점수를 재계산했다. 아래와 같이 평가 표본에 차이가 있었다. |
| [SCALE](https://arxiv.org/abs/2609.00093) · [구현](https://github.com/LinGinQiu/SCALE/tree/0e6b0b8ec14f83425f9962d4b8888a8940aa89f0) | CrowdSourced 등 불균형 분류를 다룬다. | 균형 정확도와 전체 정확도의 순위를 섞지 않는다. |

[153개 파일 목록과 SHA-256](../../results/19-25/25/reference_index.csv) · [공개값 대조](../../src/graphmrs/references25.py) · [MONSTER 원본 비교](../../src/graphmrs/monster25.py)

일부 대형 자료에서 [aeon의 메모리·정수 범위 문제](https://github.com/aeon-toolkit/aeon/issues/3737)가 보고됐다. 해당 이슈는 닫힌 상태다. 이력이 있다고 해서 모든 누락의 원인을 확인한 것은 아니다. 결측 점수는 패배·0점으로 세지 않는다. 공개 최고점은 서로 다른 모델의 **과제별 최댓값**이며 하나의 시스템이 달성한 평균과 다르다.

### 같은 이름이나 비슷한 이름에 대한 확인

- 개발 자료의 [FordA와 FordB](https://www.timeseriesclassification.com/description.php?Dataset=FordA)는 엔진 소음 진단이다. [FordChallenge](https://huggingface.co/datasets/monster-monash/FordChallenge)는 운전자 주의 상태 판별이다. 이름에 Ford가 공통이지만 원 연구와 관측 대상이 다르다.
- [Phoneme](https://www.timeseriesclassification.com/description.php?Dataset=Phoneme)과 [PhonemeSpectra](https://www.timeseriesclassification.com/description.php?Dataset=PhonemeSpectra)는 같은 음성 연구에서 유래했다. 과거 입력과 수치가 달라도 원자료가 독립이라는 보장이 없어 후자를 보조 결과로만 둔다.
- [원본 식별자와 검증값](../../results/19-25/20/holdout_files.csv)은 파일 18개, 약 3.20 GB다. 원본 분할의 참가자, 인접 위치와 시점의 종속성은 보존한다. 다른 사람·지역·시점으로 전이한 정도를 별도로 추론하지 않는다.

### 같은 분할인지 원본으로 확인한 결과

[MONSTER 대조표](../../results/19-25/25/monster_split.csv)의 CrowdSourced, FordChallenge, STEW, Tiselac, USCActivity에서 TRAIN과 TEST를 합친 **232,973행**이 같은 순서로 float32에서 일치했다. 훈련부에서 대응시킨 클래스와 맞지 않은 행도 없었다. 각 논문의 점수를 가져오기 전 실제 평가 표본을 별도로 확인했다.

**The Meta-Learning Gap**　[저자의 자료 처리 코드](https://github.com/urav06/research/blob/822722cdd53f5bfb1e81fe51211bbb207e858852/tsckit/data.py#L64-L96)는 100% 조건에서도 층화 복원추출을 한다. 원래 시험 순서대로 공개 예측을 비교하면 0/24, 같은 난수 42로 다시 표집하면 **24/24**개 보고 정확도가 일치했다. 같은 크기라도 일부 행은 반복되고 일부는 빠진다. [방법별 재계산과 출처](../../results/19-25/25/peer_check.csv)

| 자료 | 훈련 원본 → 표집에 포함된 고유 행 | 시험 원본 → 표집에 포함된 고유 행 |
|---|---:|---:|
| FordChallenge | 29,003 → 18,283 | 7,254 → 4,550 |
| Tiselac | 79,907 → 50,375 | 19,780 → 12,445 |
| USCActivity | 43,060 → 26,998 | 13,168 → 8,277 |

따라서 보고된 성적을 전부 재현해도 원래 시험 사례를 정확히 한 번씩 보는 MRS 표에 합산하지 않았다. 고유 행은 원본 인덱스 기준이다.

**[Big Models, Small Gains](https://arxiv.org/abs/2611.06988)**　[저자의 반복별 기록](https://github.com/Rachet2006/frozen-forecasters-monster/blob/7f036d48e112a062350584606fab2fd86c869ffb/results/runs_ablation.csv)을 포함한 [7개 결과 파일](../../results/19-25/25/forecaster_files.csv)에서 같은 0번 분할과 시험 건수를 확인했다. 아래는 CrowdSourced에서 라벨 비율별로 단일 최고 성적이 나온 설정과 해당 설정의 5회 평균이다. 평균 기준으로 최고인 설정은 다를 수 있다.

| 허용한 훈련 라벨 | 설정 | 5회 평균 | 단일 최고 | 최고 적중 / 2,833 |
|---|---|---:|---:|---:|
| 100% · 9,456 | A/k2 | 77.48% | 77.48% | 2,195 |
| 10% · 945 | A/k1 | 77.28% | 79.21% | 2,244 |
| 1% · 94 | A/k1 | 71.04% | **81.26%** | 2,302 |

[집계 코드](../../src/graphmrs/forecasters25.py) · [조건·반복별 요약](../../results/19-25/25/forecaster_results.csv) · [MRS의 보조 비교](../../records/25.md)

100%에서 가장 높았던 값과 MRS 보조 결과의 차이는 단일 모델 +26건, 투표 +43건이다. MRS는 후보 선택에 훈련부를 사용할 수 있고 최종 SVM은 4,096건에 적합했다. 사용한 연산량·튜닝·전처리는 동일하지 않다. 다른 논문의 예측 벡터를 확보하지 못해 표본별 쌍대 검정도 불가능하다. 더 높은 단일 성적이 있는 저라벨 조건과 반복 평균 모두 공개하고 세계 최고 판정은 유보한다.

### 같은 뇌파 연구에서 다른 분할을 사용한 사례

- [EEG-X v2, 표와 부록](https://arxiv.org/pdf/2511.08861v2#page=9) · [저자 구현](https://github.com/Emotiv/EEG-X)도 같은 13명의 눈 개폐 분류를 다뤘고 **86.89 ± 1.28%**를 보고했다. 원문의 [표본과 분할 설명](https://arxiv.org/pdf/2511.08861v2#page=22)은 12,296개 신호, 참가자 단위 무작위 20% 시험이다. MRS는 12,289개 신호와 MONSTER 고정 0번 분할을 썼다. 사전학습과 시험 구성에 차이가 있어 순위를 합칠 수 없다.
- [시간축 불일치 진단 논문](https://arxiv.org/pdf/2609.14595#page=4) · [실험 코드](https://github.com/sbuschjaeger/mdl-temporal-misalignment/tree/c68392af9ea34633bbe2aa03beae48bb69a1a0bb)는 MONSTER 5개 분할에서 센서 시차의 영향을 시험했다. 해당 집계값을 원래 센서 시점과 0번 분할의 단일 결과로 사용하지 않았다.

### 독창성과 검증 범위

[MetaD2A](https://github.com/HayeonLee/MetaD2A), [Progressive NAG](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_Progressive_Neural_Architecture_Generation_CVPR_2026_paper.pdf), [DGPO](https://arxiv.org/abs/2602.19261) 등의 데이터 조건부 생성, 유효 구조 생성 및 보상 학습에 선례가 있다. [NATS-Bench](https://github.com/D-X-Y/NATS-Bench/issues)와 [Multiverse](https://github.com/aeon-toolkit/multiverse/issues/33)의 자료·측정 관련 이슈도 재확인했다. 21·24단계의 대조 실험은 이 구현에서 어떤 신호가 작동했는지에 대한 근거다. 동일 조합의 논문을 발견하지 못했다는 것만으로 최초성을 입증할 수 없다.
