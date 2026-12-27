# MRS 성능 개선 기록

[11K 신규 20종](../research/11i-k/k.md)에서 수식 추천을 적용하자 기존 11F보다 **평균 정확도는 1.02%p 높았고, 실행 속도는 중앙값 기준 5.73배 빨랐다.** 20종 모두 시간이 줄었고, 그중 12종은 정확도도 유지되거나 올랐다.

## [12 · 30종에서 수식 추천과 고정 비교](../research/12-18/12.md)

| 데이터셋 · 방법 | 정확도 | 공개 비교 최고 | 차이 | MRS 12계열 전부 계산 대비 속도 |
|---|---:|---:|---:|---:|
| [GestureMidAirD2_eq · 고정 세 계열](../research/12-18/12.md) | 96/130 · 73.85% | 70.77% | +3.08%p | 2.53배 |
| [DodgerLoopDay_nmv · 추천](../research/12-18/12.md) | 53/77 · 68.83% | 68.83% | 동률 | 1.41배 |
| [DodgerLoopWeekend_nmv · 추천](../research/12-18/12.md) | 124/126 · 98.41% | 98.41% | 동률 | 1.61배 |
| [KINECAL-QSEO · 추천](../research/12-18/12.md) | 16/17 · 94.12% | 94.12% | 동률 | 2.57배 |
| [KERAAL-CTK · 추천](../research/12-18/12.md) | 13/14 · 92.86% | 100.00% | −7.14%p | 2.85배 |
| [30종 평균 · 추천](../results/12-18/12/test_comparison.csv) | 78.73% | — | 고정 대비 +0.05%p | 중앙 1.74배 |
| [30종 평균 · 고정](../results/12-18/12/test_summary.csv) | 78.68% | — | — | 중앙 2.68배 |

[공개 비교](../results/12-18/12/expanded_scores.csv)는 분할 0의 별칭 및 사전학습 모델까지 확인한 참고 최고점이다. 세계 기록을 의미하지 않는다. GestureMidAirD2_eq는 고정과 소표본, 전체 계산이 동률이었고 추천기는 70.00%였다. 12단계는 [동일 기기에서 3회씩 측정](../results/12-18/12/test_predictions.csv)한 표본 추출·추천·적합·예측 합산 중앙값이다. 11K의 속도 비교 기준과 다르다.

## 11단계 데이터셋별 정확도와 연산 비용

> [12단계에서 확인한 11K 구현 영향](../research/12-18/12-correction.md) · 표의 11K 수치는 기존 구현에서 재현한 기록이다. 공분산 요약을 교정하면 Lightning2는 88.52%, BirdChicken은 95.00%다. 기존 실행 시간과 메모리 측정은 원래 버전에만 해당한다.

**정확도 차이**는 같은 기본 분할의 공개 비교표 최고점 대비다. **속도와 메모리**는 같은 컴퓨터에서 측정한 기존 MRS 11F 대비다. 대시는 해당 조건으로 비교한 기록이 없는 경우다.

| 데이터셋 · 모델 | MRS 정확도 | 공개 최고점 | 차이 | 11F 대비 속도 | 최대 메모리 변화 |
|---|---:|---:|---:|---|---:|
| [EyesOpenShut · 11F](../research/11d-h/eye.md) | 71.43% | 59.52% | **+11.90%p** | — | — |
| [Lightning2 · 11K](../results/11i-k/uni.csv) | 91.80% | 86.89% | **+4.92%p** | 전체 5.64배 | — |
| [UWaveGestureLibrary · 11C](../results/11d-h/h_comparison.csv) | 95.63% | 94.06% | **+1.56%p** | — | — |
| [ButtonPress · 고정식](../research/11d-h/transfer.md) | 100% | 100% | 0%p | 전체 **48.24배** | — |
| [Heartbeat · 고정식](../research/11d-h/transfer.md) | 74.63% | 78.54% | −3.90%p | 전체 **25.49배** | — |
| [IRDS-EFL · 11K](../results/11i-k/engineering.csv) | 61.54% | 88.46% | −26.92%p | 학습 **15.58배** · 예측 **17.84배** | **38.4% 감소** |
| [EOGHorizontalSignal · 11K](../results/11i-k/engineering.csv) | 66.57% | 69.61% | −3.04%p | 학습 6.65배 · 예측 4.15배 | 18.5% 감소 |
| [BirdChicken · 11K](../results/11i-k/engineering.csv) | 90.00% | 100% | −10.00%p | 학습 6.22배 · 예측 6.47배 | 1.8% 증가 |
| [UIPRMD-HS-C · 11K](../results/11i-k/multi.csv) | 100% | 100% | 0%p | 전체 15.81배 | — |
| [UIPRMD-STS-C · 11K](../results/11i-k/multi.csv) | 100% | 100% | 0%p | 전체 21.40배 | — |
| [UIPRMD-IL-C · 11L](../results/11i-k/l_comparison.csv) | 94.44% | 94.44% | 0%p | — | — |
| [UIPRMD-SSA-C · 11L](../results/11i-k/l_comparison.csv) | 100% | 100% | 0%p | — | — |
| [UIPRMD-SSS-C · 11L](../results/11i-k/l_comparison.csv) | 100% | 100% | 0%p | — | — |

전체 속도는 수식 계산부터 학습과 시험 예측까지 포함한다. 11K의 과제별 전체 실행은 1회, 학습·예측 분리 측정과 고정식 비교는 3회다. 11L은 11F와 직접 시간을 비교하지 않았다. [12계열 전체와 비교](../results/11i-k/l_summary.csv)하면 11L은 중앙 3.34배 빨랐다.

### 공개 최고점과 비교할 때

- **EyesOpenShut**은 32개 방법 중 STSF와 TimesNet이 25/42, 11F가 30/42였다. 한 사람의 뇌파여서 다른 사람에게도 우위가 유지될지는 알 수 없다.
- **Lightning2**는 8개 방법 중 PF가 53/61, 11K가 56/61이었다. [추가 논문](https://arxiv.org/pdf/2510.01658#page=20)에 93.4%가 보고돼 세계 기록 경신으로 분류하지 않았다.
- **UWaveGestureLibrary**는 32개 방법 중 Arsenal·HC2·ROCKET이 301/320, 11C가 306/320이었다. 11C는 11H의 대조군이었고 주 모델인 11F는 93.75%였다.
- 신규 20종과 [후속 12종](../research/11i-k/l.md)에서 **공동 최고점은 5건**이었다. 각 과제는 17개 공개 방법과 비교했다. 위 표의 UIPRMD 순서로 18/18, 36/36, 17/18, 18/18, 18/18을 맞혔다. 11L 세 건은 고정 경로를 사용했다. 이전 [BasicMotions·Epilepsy](../research/cycle2/11c-results.md)도 100% 공동 최고점이었다.

[Multiverse 기본 분할](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse)과 [Bake Off 최고 방법 모음](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/tree/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62/results/best)의 0번 분할에서 비교했다. 차이는 반올림 전 정확도에서 계산했다. 이 표는 각 자료의 확인 가능한 비교 범위를 명시하며, 모든 논문을 포함한 세계 순위 인증을 뜻하지 않는다.

[EEG 분류 연구](https://data.mlr.press/assets/pdf/v03-8.pdf#page=25)에서 EyesOpenShut의 가장 높은 정확도는 57.14%였다. 더 높은 Multiverse 점수를 기준으로 썼다. 표본이 작아 5건 차이의 통계적 우위는 확정하지 못했다. 사후에 공분산 두 표현을 따로 평가한 78.57%도 경신 항목에서 제외했다.

## 정확도와 시간의 변화

| 비교 기준 → 11K 추천 | 평균 정확도 | 차이 | 20종 시간 합계 | 과제별 중앙 배율 |
|---|---:|---:|---:|---:|
| [11F 전체 탐색](../results/11i-k/summary.csv) | 78.97 → 79.99% | +1.02%p | 180.20 → 22.56초 | **5.73배** |
| [같은 목록의 12계열 전부](../results/11i-k/summary.csv) | 80.69 → 79.99% | −0.70%p | 61.49 → 22.56초 | **2.42배** |
| [3계열 고정](../results/11i-k/comparison.csv) | 80.57 → 79.99% | −0.58%p | 20.18 → 22.56초 | 0.94배 |

[추천기](../src/prior/shortlist.py)는 12계열 중 3계열만 계산해 후보식을 61개에서 21개로 줄였다. 반면 국소 패턴·구간 통계·웨이블릿을 고정한 방식은 추천보다 평균 정확도가 높고 시간도 짧았다. 11F 대비 평균 차이의 95% 구간은 −2.38~+5.10%p다.

자료 읽기와 최초 추천기 준비를 제외하고 입력 요약, 전처리, 학습과 예측을 측정했다. 단변량과 다변량은 각각 별도 프로세스에서 수치 연산 한 스레드로 실행했다. 11F 대비 전체 합계의 비율은 7.99배다.

## 학습과 예측을 분리한 측정

| 과제 | 11F 대비 정확도 | 학습 시간 | 예측 시간 | 최대 메모리 |
|---|---:|---:|---:|---:|
| IRDS-EFL | +7.69%p | 8.480 → 0.544초 | 8.021 → 0.450초 | 325.6 → 200.7 MiB |
| EOGHorizontalSignal | +2.49%p | 5.216 → 0.784초 | 3.862 → 0.931초 | 207.1 → 168.7 MiB |
| BirdChicken | −10.00%p | 0.319 → 0.051초 | 0.179 → 0.028초 | 139.6 → 142.1 MiB |

[별도 프로세스로 3회씩 측정한 중앙값](../research/11i-k/engineering.md)이다. 메모리는 Windows 프로세스 전체의 최대 작업 집합이다. BirdChicken은 최초 추천기 준비까지 합치면 0.498 → 0.607초로 더 오래 걸렸다.

- **추천기 재사용**은 [5회 측정](../results/11i-k/reuse.csv)에서 준비 시간이 0.516 → 0.020초로 줄어 **26.11배** 빨랐다. 94개 과제의 1,128개 점수를 비교해 추천 순서가 같음을 확인했다. [과거 학습표 생성](../results/11i-k/offline.csv)에 59.10초, 1.31 MB 트리 내보내기에 0.102초가 한 번 들었다.
- **고정 공분산 수식**은 [3회 반복](../results/11i-k/repeat.csv)에서 ButtonPress 34.296 → 0.711초, Heartbeat 54.345 → 2.132초였다. 11F와 고정 비교식 세 모델 전체를 번갈아 실행했다. 상단 표는 세 표현의 평균식을 사용한 정확도와 시간비의 중앙값을 표시한다. 두 과제 모두 11F와 정답 수가 같았다.

## 빠짐없이 보기

- [11K의 20종 전체](../results/11i-k/comparison.csv)와 [방법별 공개 정확도](../results/11i-k/public.csv)
- [11L의 12종 전체](../results/11i-k/l_comparison.csv)와 [방법별 공개 정확도](../results/11i-k/l_public.csv)
- [11G](../results/11d-h/g_comparison.csv) · [11H 다변량](../results/11d-h/h_comparison.csv) · [11H 단변량](../results/11d-h/u_comparison.csv) · [추가 검증](../results/11d-h/transfer_comparison.csv)

Fungi는 사전에 고정한 8개 방법의 공개 표에 없어 순위를 매기지 않았다. BeijingPM10Quality와 두 Asphalt 가공판은 원본과 이름이 달라 참고용이다. 시험 분할이 단지 같은 크기라는 이유만으로 버전이 같다고 가정하지 않는다.
