# 11C · 여러 센서에서 수식과 규제를 함께 고르면

[사전 계획](11c-plan.md) · [구현](../../src/cycle2/multi.py) · [선택한 구조와 정확도](../../results/cycle2/multi_compare.csv) · [평균과 구간](../../results/cycle2/multi_summary.csv) · [파일 해시](../../results/cycle2/uea_files.csv)

**12종 평균 75.62%, 11B 다변량 확장 대비 +2.38%p였다.** 8승 1무 3패, 차이 중앙값 +0.91%p다. 평균 차이의 과제 단위 95% 구간은 −0.12~+4.84%p로 사전 우위 기준에는 미달했다. Libras에서 훈련과 같은 시험 입력이 19개였다. 이 과제 전체를 빼면 +1.84%p(−0.57~+4.25)다.

| 과제 | MRS | 11B 확장 | 선택한 분기¹ |
|---|---:|---:|---|
| ArticularyWordRecognition | 99.00 | 99.33 | P·X·S |
| AtrialFibrillation | 40.00 | 33.33 | X |
| BasicMotions | **100.00** | 100.00 | P·S |
| Epilepsy | **100.00** | 98.55 | P·D·S |
| ERing | 97.41 | 97.04 | P·X·S |
| EthanolConcentration | 43.35 | 42.97 | P |
| FingerMovements | 64.00 | 56.00 | X |
| HandMovementDirection | 58.11 | 51.35 | X |
| Handwriting | 38.35 | 44.47 | P |
| Libras | 91.67 | 83.33 | P·D·S |
| NATOPS | 90.00 | 92.22 | P·S |
| RacketSports | 85.53 | 80.26 | P·X·S |

¹ P는 원본 PPV, D는 차분 PPV, X는 정렬된 파형, S는 통계와 채널 간 상관이다. 11B 확장은 센서별 원래 PPV 특징을 연결하고 표준화한 뒤 이전 규제 규칙을 적용한다.

## 무엇이 도움이 됐나?

- **규제 범위**. 0.01과 0.1만 쓴 대조군은 72.71%였다. 더 작은 계수까지 탐색한 모델이 +2.90%p(+0.94~+4.96) 앞섰다. 12종 중 7종이 가장 작은 0.00001을 택했다. 이 비교는 탐색 범위 변화에 따른 구조 변경도 포함한다.
- **분기 선택**. 4개 분기를 항상 포함하고 상호작용과 규제만 고른 대조는 71.70%였다. 선택형이 +3.92%p(+0.48~+8.00) 앞섰다. 보조 비교 둘은 다중 검정 보정을 하지 않았다. 새 과제에서 재검증할 가치가 있다.
- **비용**. 채널별 기본 PPV 12.89초, 추가 특징 13.12초, 구조 선택 1.46초, 모든 대조 규칙 풀이 0.05초를 사용했다. 총 150개 선택지를 30번의 고유분해로 평가했다. 기본 PPV만 쓰는 방식보다 계산량이 늘었다. 앞선 단변량 실험과 과제가 달라 두 실험의 시간 비율을 가속률로 해석할 수 없다.

## 외부 기록 대조

[aeon Multiverse 저자 자료](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse)의 정확도 열 0을 과제명으로 맞췄다. [출처 32개](../../results/cycle2/multi_sources.csv) 중 22개가 12종 전체를 포함한다. 같은 12종에서 HC2 77.79%, MRS 75.62%, MRHydra 73.79%였다. 외부 모델은 훈련 예산과 전처리를 통제하지 못했다. 이 비교는 사후 참고용이다.

[과제별 공개 결과 순위](../../results/cycle2/multi_ranks.csv)에서 BasicMotions·Epilepsy·FingerMovements가 공동 1위였다. FingerMovements는 22개 비교 방법 중 LITETime-MV와 64%로 같지만, [NeurIPS 2024 논문 표 A2](https://papers.neurips.cc/paper_files/paper/2024/file/0898f05f6c1d247be3eab8da93d33da1-Paper-Conference.pdf#page=17)의 DSN+S3는 66%를 보고했다. 이 자료만으로 세계 최고 성능 경신을 주장할 수 없다.
