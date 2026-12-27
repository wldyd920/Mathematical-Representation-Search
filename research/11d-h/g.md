# 11G · 외부 12종과 공개 방법 32개 비교

[사전 규칙](g-plan.md) · [전체 분할별 결과](../../results/11d-h/g_comparison.csv) · [방법별 집계](../../results/11d-h/g_summary.csv) · [계수](../../results/11d-h/g_weights.csv)

## 주 결과

고정한 11F는 74.98%로 11C 72.45% 대비 **8승 2무 2패**였다. 차이는 +2.53%p, [과제군 부트스트랩 95% 구간](../../results/11d-h/g_interval.csv)은 −0.96~+7.33%p다. 하한이 0을 넘지 않아 사전 개선 조건은 미충족이다. EyesOpenShut을 제외하면 +0.59%p다. Blink에서 시험 450건 중 50건의 입력이 훈련에 그대로 존재했다. 해당 과제를 통째로 제외하면 +2.74%p다.

| 비교 | 11C | 11D | 11E | 11F 고정 | MRHydra |
|---|---:|---:|---:|---:|---:|
| 독립 12종 | 72.45% | 72.51% | 77.28% | 74.98% | 80.28% |
| 공개 32개가 모두 있는 9종 | 72.64% | [상세](../../results/11d-h/g_summary.csv) | 78.41% | 75.77% | 79.57% |

11E 단일식이 11F보다 좋았다. StandWalkJump의 9/15와 6/15 차이가 평균 격차 중 1.67%p를 설명한다. 주 모델은 그대로 유지한다. 일부 과제는 방법 수가 17개 또는 22개다. Asphalt의 길이 보정판은 이름 차이로 참고용이다. 평균 전체 탐색과 예측은 과제당 8.89초, 프로세스 최대 작업 집합은 약 300 MiB였다. [원시 측정](../../results/11d-h/g.csv)

## EyesOpenShut에서 찾은 신호

[공식 과제](https://www.timeseriesclassification.com/description.php?Dataset=EyesOpenShut)는 한 사람의 14채널 뇌파를 1초씩 나눠 눈을 뜨거나 감은 상태를 분류한다. 훈련 56개와 시험 42개다. 파일 머리말의 길이 127과 달리 실제 관측치는 채널당 128개이며 공식 설명과 일치한다.

| 같은 기본 분할의 정확도 | 정답 수 | 정확도 |
|---|---:|---:|
| 11C | 20 | 47.62% |
| [EEG 논문 표의 최고 R-MDM](https://data.mlr.press/assets/pdf/v03-8.pdf#page=25) | 24 | 57.14% |
| [Multiverse](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse) 32개 최고 STSF·TimesNet | 25 | 59.52% |
| **사전 고정 11F** | **30** | **71.43%** |
| 진단용 11E | 31 | 73.81% |

고정 규칙은 [공개 32개 결과](../../results/11d-h/g_reference.csv)의 최고점보다 5건, **11.90%p** 높다. 상위 두 수식의 가중치 합 65.15%가 차분과 채널별 표준화의 로그 공분산을 함께 쓴다. 센서의 절대값보다 함께 움직이는 방식에 주목한 결과다. 기여 원인을 분리하는 후속 검증이 필요하다.

공식 분할과 [EEG 별도 표](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/eeg/accuracy_mean.csv), 논문을 대조했다. 원래 UCI의 한 시점 단위 결과나 AUC와 섞지 않았다. 공개 방법별 예측을 확보하지 못해 이들에 대한 쌍별 유의성은 알 수 없다. 12종 중 최고 사례이며 새 사람에 대한 성능이나 전 세계 모든 모델 대비 우위로 확대할 수 없다.

[11H 및 추가 검증 계획](h-plan.md)
