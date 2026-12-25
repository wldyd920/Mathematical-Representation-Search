# 03단계 · 결과표와 출처

[연구 요약](../../research/03-data-understanding/README.md) · [재현 코드](../../src/phase03/README.md) · [비교 그림](comparison.png)

## 결과를 읽는 순서

1. [집단별 평균](macro.csv) → [35종 개별 점수](datasets.csv) → [53개 분할의 실제 선택](followup.csv) → [318개 후보의 점수](diagnostics.csv)
2. [짝지은 차이와 승·무·패](comparison.csv) · [추가 8종의 소표본 민감도](sensitivity.csv) · [동일 입력 확인](overlap.csv) · [중복 자료 제외](robustness.csv)
3. [차분 뒤 주파수 변환의 효과](spectra.csv) · [훈련 측 시간](timing.csv)

`initial`은 첫 27종, `extra`는 후속 신호 8종이다. `seed`는 공식 분할 자료에서는 내부 검증의 난수 시드로 쓰였다. `raw`는 원본 유지, `corrected`는 분리도, `leave_one`은 자기 제외, `internal_cv`는 3분할 교차검증으로 변환을 고른 뒤 평가한 균형 정확도다. `oracle`은 여섯 후보 중 사후 최고점이다. `rho_q`, `rho_loo`, `rho_cv`는 각 기준의 순위와 평가 정확도 순위 사이 스피어만 상관이다.

`diagnostics.csv`의 `q`, `loo`, `cv`는 각 후보의 훈련 측 점수이고 `ba`는 평가 균형 정확도다. 정확도는 0~1 비율이다. `comparison.csv`의 `pp`, `lo`, `hi`는 %p 단위의 평균 차이와 95% 구간이다. `_ms`는 밀리초다. 시간 비교에는 같은 범위를 반복 측정한 `timing.csv`를 사용한다.

## 첫 검증과 대조 실험

| 자료 | 확인할 내용 |
|---|---|
| [분할별 데이터 표현](profiles.csv) | `v00`~`v18`은 훈련 측 표현이다. `rho`는 훈련·평가 분리도 순위 상관, `same_best`는 두 분리도 1위 일치 여부다. 평가 통계는 후보 선택에 사용하지 않는다. |
| [변환별 분리도](effects.csv) · [선택 기준 비교](choices.csv) | `q_regret`과 `ba_regret`은 사후 최선과의 차이다. `gain`은 원본 대비 정확도 차이로 100을 곱하면 %p다. |
| [불변성](invariance.csv) · [범주 인코딩](roles.csv) | 좌표 묶음마다 최대 절대 변화를 기록했다. `role_aware=1`은 원핫 처리다. |
| [합성 과제 조건별 평균](paired.csv) · [반복별 값](controls.csv) | `hit`는 두 과제의 방향 적중률, `both`는 두 방향 모두 정답인 비율이다. |
| [주가 변수 역할](stock_fields.csv) · [시점 검사](stock_audit.csv) | 주간 마감 시점에서 쓸 수 있는 열과 분기 경계를 점검했다. |

## 공개 데이터 출처

- 표는 [scikit-learn 내장 자료](https://scikit-learn.org/stable/datasets/toy_dataset.html)의 Iris, Wine, Breast Cancer Wisconsin과 UCI의 [Car Evaluation](https://archive.ics.uci.edu/dataset/19/car%2Bevaluation), [Credit Approval](https://archive.ics.uci.edu/dataset/27/credit%2Bapproval), [Tic-Tac-Toe](https://archive.ics.uci.edu/dataset/101/tic%2Btac%2Btoe%2Bendgame), [Balance Scale](https://archive.ics.uci.edu/dataset/12/balance%2Bscale), [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote%2Bauthentication)을 사용했다.
- 이미지는 scikit-learn Digits와 [MNIST](https://keras.io/api/datasets/mnist/), [Fashion-MNIST](https://keras.io/api/datasets/fashion_mnist/)다. 뒤 두 자료는 공식 분할에서 추출한 부분집합이다.
- 단일 채널 신호 24종은 [TSML 자료 목록](https://github.com/time-series-machine-learning/tsml-repo)의 Zenodo 파일을 썼다. [GunPoint 기록 예시](https://zenodo.org/records/11191244)처럼 TRAIN과 TEST가 따로 있다. 관측 시간 외에도 도형이나 분광 자료 등 여러 축이 섞여 있다. 이 실험은 신호 전체를 보고 클래스를 구분한다.
- [Dow Jones Index](https://archive.ics.uci.edu/dataset/312/dow%2Bjones%2Bindex)는 시간 경계 검사 전용이며 35종의 분류 성적에 포함하지 않았다.

[처음 내려받은 43개 파일](sources.csv) · [추가 16개 파일](extra_sources.csv)에 개별 URL, 크기, SHA-256을 기록했다. scikit-learn에 포함된 네 자료는 라이브러리 버전으로 고정했다. 원자료는 재배포하지 않는다.
