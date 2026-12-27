# MRS 성능 기록

**[학습 시간·예측 속도·메모리 개선표](engineering.md)** · [전체 연구](../README.md) · [11I–11L](../research/11i-k/README.md)

신규 주 평가 20종과 후속 12종에서 지정한 공개 비교표를 넘은 것은 **Lightning2 한 건**이다. 추가 논문에 더 높은 점수가 있어 세계 기록 경신으로 분류하지 않았다. 공개 최고점 동률은 5건이었다. 이 중 다수는 같은 원천에서 파생된 운동 분류 과제다.

## 공개 비교표의 기존 최고점보다 높았던 기록

| 과제와 근거 | 모델 | 비교표 최고 | MRS | 정확도 차이 | 해석 |
|---|---|---:|---:|---:|---|
| [EyesOpenShut](../research/11d-h/eye.md) | 11F | 59.52% · STSF, TimesNet | **71.43%** (30/42) | **+11.90%p** | 32개 비교법 중 최고보다 5건 우세. 한 사람의 뇌파 |
| [UWaveGestureLibrary](../results/11d-h/h_comparison.csv) | 11C | 94.06% · Arsenal, HC2, ROCKET | **95.63%** (306/320) | **+1.56%p** | 32개 방법과 비교. 11H의 대조군 성과이며 주 모델 11F는 93.75% |
| [Lightning2](../results/11i-k/comparison.csv) | 11K | 86.89% · PF | **91.80%** (56/61) | **+4.92%p** | 8개 비교법보다 3건 우세. [추가 논문](https://arxiv.org/pdf/2510.01658#page=20)은 93.4% |

[Multiverse 기본 분할](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse)과 [Bake Off 최고 방법 모음](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/tree/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62/results/best)의 0번 분할에서 비교했다. 차이는 반올림 전 정확도에서 계산했다. 이 표는 각 자료의 확인 가능한 비교 범위를 명시하며, 모든 논문을 포함한 세계 순위 인증을 뜻하지 않는다.

[EEG 분류 연구](https://data.mlr.press/assets/pdf/v03-8.pdf#page=25)에서 EyesOpenShut의 가장 높은 정확도는 57.14%였다. 더 높은 Multiverse 점수를 기준으로 썼다. 표본이 작아 5건 차이의 통계적 우위는 확정하지 못했다. 사후에 공분산 두 표현을 따로 평가한 78.57%도 경신 항목에서 제외했다.

## 신규 자료의 공동 최고점

| 과제 | 단계 | 공개 최고와 MRS | 차이 | 시험 정답 | 공개 방법 수 |
|---|---|---:|---:|---:|---:|
| [UIPRMD-HS-C](../results/11i-k/multi.csv) | 11K | 100% | 0%p | 18/18 | 17 |
| [UIPRMD-STS-C](../results/11i-k/multi.csv) | 11K | 100% | 0%p | 36/36 | 17 |
| [UIPRMD-IL-C](../results/11i-k/l_comparison.csv) | 11L 고정 경로 | 94.44% | 0%p | 17/18 | 17 |
| [UIPRMD-SSA-C](../results/11i-k/l_comparison.csv) | 11L 고정 경로 | 100% | 0%p | 18/18 | 17 |
| [UIPRMD-SSS-C](../results/11i-k/l_comparison.csv) | 11L 고정 경로 | 100% | 0%p | 18/18 | 17 |

이전 연구의 공동 최고 사례로 [BasicMotions·Epilepsy](../research/cycle2/11c-results.md)와 [ButtonPress](../research/11d-h/transfer.md)도 100%를 기록했다.

## 빠짐없이 보기

- [11K의 20종 전체](../results/11i-k/comparison.csv)와 [방법별 공개 정확도](../results/11i-k/public.csv)
- [11L의 12종 전체](../results/11i-k/l_comparison.csv)와 [방법별 공개 정확도](../results/11i-k/l_public.csv)
- [11G](../results/11d-h/g_comparison.csv) · [11H 다변량](../results/11d-h/h_comparison.csv) · [11H 단변량](../results/11d-h/u_comparison.csv) · [추가 검증](../results/11d-h/transfer_comparison.csv)

Fungi는 사전에 고정한 8개 방법의 공개 표에 없어 순위를 매기지 않았다. BeijingPM10Quality와 두 Asphalt 가공판은 원본과 이름이 달라 참고용이다. 시험 분할이 단지 같은 크기라는 이유만으로 버전이 같다고 가정하지 않는다.
