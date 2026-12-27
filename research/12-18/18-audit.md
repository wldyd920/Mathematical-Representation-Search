# 18 · 비교표의 1위와 알려진 최고 기록은 같을까?

[주 평가](18.md) · [자료별 표](../../records/18.md) · [사전 검토](18-review.md) · [반복 분할 규약](18-repeat-plan.md)

2026-12-28 KST. 시험 결과를 본 뒤 한 보충 확인이다. 미리 정한 비교표의 수치는 유지하고, 더 넓게 확인한 결과를 아래에 구분한다.

## EigenWorms에서 확인된 선행 100%

| 근거 | 정확도 | MRS 130/131과의 차이 |
|---|---:|---:|
| [Multiverse의 MRHydra](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse/MRHydra/MRHydra_accuracy.csv) | 97.71% | +1.53%p |
| [Fauvel 등, XEM 표 7의 RFM](https://arxiv.org/pdf/2005.03645#page=22) | **100%** | **−0.76%p** |

[논문 16쪽 표 4](https://arxiv.org/pdf/2005.03645#page=16)는 UEA의 원래 분할과 훈련 128·시험 131개, 길이 17,984, 6채널과 5개 범주를 명시한다. 표 7의 RM은 XEM 저자가 함께 평가한 다변량 랜덤 포레스트다. 100%는 XEM 자체 성적과 구분한다. [초판 15쪽](https://arxiv.org/pdf/2005.03645v1#page=15)에도 같은 수치가 있다. 표 7의 주석과 열을 직접 대조했다. [공식 코드](https://github.com/XAIseries/XEM/tree/b27544ae39c661082df49b629c1fabb269ef0dae)에서 해당 실행의 원시 예측·파일 해시를 확인할 수 없었다. 저자 보고값을 새로 재현한 것으로 세지 않는다.

[Multiverse 문헌 자료](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/published_results)에서 미리 목록을 정한 CSV 118개를 확인했다. 세 후보의 이름과 EigenWorms의 약어를 첫 열에서 찾고 훈련 수와 길이 등의 열을 뺐다. 44개 파일에 399개 수치가 있었다. Xiao2021RTFN과 [Baldan2021CMFMTS 표](https://digibug.ugr.es/bitstream/10481/69514/1/1-s2.0-S0020025521004825-main.pdf#page=9)에 같은 RFM 값이 있었다. 같은 값의 재인용일 수 있으므로 독립 2회로 세지 않았다. 문헌 표의 다른 값들은 이름과 수치로만 선별했으며 조건이 검증된 순위에 섞지 않았다. 이름 검색은 다른 약어와 표의 배치를 놓칠 수 있다.

[검색 코드](../../src/mrs/papers18.py) · [파일별 일치](../../results/12-18/18/paper_matches.csv) · [대조한 칸](../../results/12-18/18/paper_screen.csv) · [원문 확인](../../results/12-18/18/literature_check.csv)

## 입력이 겹친 경우

[원본 행과 변환 입력](../../results/12-18/18/identity.csv)을 따로 비교했다. 7종의 시험 118건이 훈련에 있었다. 소수점 7자리 반올림 또는 채널·길이 축소 때문에 새로 일치한 사례는 0건이었다. 같은 입력에 서로 다른 분류 정답을 부여한 경우도 없었다. 이런 자료에서는 시험 수가 독립 사례 수보다 많을 수 있다.

| 자료 | 원래 분할 | 훈련과 겹친 시험 제외 | 남은 시험에서도 같은 입력은 한 번씩 반영 |
|---|---:|---:|---:|
| EigenWorms | 99.24% | 99.19% | 99.11% |
| PEMS-SF | 79.19% | 61.70% | 59.15% |
| 전체 30종 평균 | 79.22% | 78.59% | 78.50% |
| 같은 30종 고정식 | 80.22% | 79.53% | 79.46% |

[UCI PEMS-SF 배포 자료](https://archive.ics.uci.edu/dataset/204/pems)를 다시 받아 963채널 × 144시점의 원 기록과 정답을 순서대로 대조했다. 훈련 267건과 시험 173건 전부 일치했다. 겹치는 79건은 이미 UCI 배포본에 있었고 모든 센서가 0인 날도 없었다. 같은 행이 생긴 이유는 이 대조만으로 결정할 수 없다.

[원자료 대조 코드](../../src/mrs/pems18.py) · [행 및 파일 해시](../../results/12-18/18/pems_source.csv) · [같은 입력의 훈련 행](../../results/12-18/18/identity_matches.csv) · [민감도](../../results/12-18/18/identity_summary.csv)

## BenzeneConcentration 판본

[이번 실험의 7채널 판본](https://zenodo.org/records/23060100)은 PT08.S2를 제거했다. 원래 회귀 목표와 이 채널 사이의 결정적 관계가 발견됐다고 배포자가 밝혔다. [이전 8채널 판본](https://zenodo.org/records/18498580)과 [직접 대조](../../results/12-18/18/version_comparison.csv)한 결과, 3,349개 훈련 정답과 5,163개 시험 정답은 같은 순서였지만 입력 차원이 달랐다. 8채널 결과를 7채널 결과의 상대 기록으로 사용하지 않았다.

## 메모리 제한의 영향

[배열 복사를 줄인 비교](18-storage-plan.md)에서는 기존에 끝난 23종의 예측 16,998건과 배치 대조 5종의 12,365건이 모두 일치했다. [행렬 연산을 나눈 대조](18-blocks-plan.md)에서 두 방식으로 모두 끝난 11종의 26,008건과 규제값도 일치했다. 이 수들은 비교별 교집합이 겹쳐 합산하지 않는다. WISDM은 9 GiB 상한 안에서 마지막 예측까지 완료할 수 없었다. [시간·메모리](../../records/18.md)는 원본 구현으로 끝난 주 평가 22종에서 비교했다.

[주 비교와 보완 비교의 차이](../../results/12-18/18/available_summary.csv) · [예측 일치 검사](../../results/12-18/18/storage_agreement.csv) · [분할 연산 일치 검사](../../results/12-18/18/block_agreement.csv)
