# 11I–11L · 수식을 먼저 추천하는 분류기

> 여기는 과거 결과를 재현하는 구현이다. [표본 축 교정 결과](../../research/12-18/12-correction.md)를 확인해야 한다. 새 추천기에는 훈련·예측 모두 `case_aligned=True`를 적용한 [구현](../mrs/correction.py)과 [학습표](../../results/12-18/12/aligned_history.csv)를 쓴다.

[연구 결과](../../research/11i-k/README.md) · [성능 개선 기록 · 정확도, 속도, 메모리](../../records/README.md)

## 내 데이터에 적용

저장소 루트에서 Python 3.10과 [이 버전들](../series/requirements.txt)을 사용한다. 수치 스레드를 한 개로 제한하려면 실행 전에 OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS를 1로 설정한다. 공개된 메타 학습표로 분류기를 준비할 수 있다. 원시 벤치마크를 받을 필요가 없다.

```python
import sys
sys.path.insert(0, "src/prior")
from routed import RoutedSearch

model = RoutedSearch().fit(x_train, y_train)
print(model.selected_)
print(model.ranking_)
print(sorted(model.formula, key=lambda z: -z["weight"])[:3])
predictions = model.predict(x_test)
```

`x_train`, `x_test`는 (표본, 채널, 시간) 또는 (표본, 시간) 실수 배열이다. 채널 순서와 시간 길이가 같고 길이는 10 이상이며 값이 유한해야 한다. `y_train`은 클래스가 둘 이상인 1차원 숫자 또는 문자열 배열이다. 라벨을 쓰므로 학습 전 추천에도 훈련 정답이 필요하다. 추천 점수는 예상 정확도가 아니다. 모델은 훈련 신호를 보유하고 예측 시 선택한 표현을 재구성한다. 1,200개 초과 훈련 입력은 클래스마다 표본 수에 비례한 K-means 중심 약 384개로 압축한다.

### 준비한 추천기 재사용

```python
from reuse import export, StoredPrior

export(model.prior, "ranker.npz")
ranker = StoredPrior("ranker.npz")
other = RoutedSearch(prior=ranker).fit(x_other, y_other)
```

저장 파일은 추천 트리와 후보 순위에 필요한 배열을 담는다. 개별 분류 문제에 맞춘 릿지 계수와 원시 입력은 저장하지 않는다. 여러 과제를 한 프로세스에서 실행한다면 같은 `model.prior`를 직접 넘겨도 된다. 사용 예제는 11K의 데이터별 3계열 추천을 따른다. 11L의 조건부 규칙은 실험용이다.

## 무엇을 계산하는가

[훈련 입력의 요약](library.py)은 최대 80개 표본·10채널·384시점의 근사 통계를 사용한다. 클래스 내 유사도와 다른 클래스와의 차이, 파형, 주파수 등 55개 값을 각 계열에 연결한다. [추천 모델](learn.py)은 과거 과제의 훈련 삭제 오차 순위를 학습한다. [3개 계열](shortlist.py)의 결합에서 최대 21식을 평가하고 표본별 삭제 잔차로 가중치를 결정한다. 한 계열의 여러 표현을 평균할 때는 훈련 자료의 열을 표준화하고 각 선형 커널의 평균 대각 성분을 맞춘다.

| 계열 | 표현 |
|---|---|
| aligned, standard, integral | 시점별 값, 표준화 파형과 차분, 평균을 뺀 누적합 |
| blocks, frequency, wavelet | 통계와 구간 요약, 로그 푸리에 크기, Haar 구간 통계 |
| lag, covariance, geometry | 시차 상관, 차분·표준화·대역별 로그 공분산, 경로 면적과 로그 공분산 |
| motif, edge, direction | 원본과 차분에서 국소 패턴 검출, 방향 정규화 후 구간 통계와 스펙트럼 |

motif와 edge는 11B의 9칸 필터 중 간격별로 24개를 고정 추출한다. 채널 최대 10개와 최대 5개 간격을 쓰고 양수 비율, 크기, 위치별 반응을 요약한다. 고정 대조는 11K의 과거 자료에서 평균 순위가 높은 motif·blocks·wavelet을 사용했다.

## 재현

원자료는 임시 폴더에 캐시한다. 저장소에 있는 추천 학습표와 결과를 검산하려면 아래 명령을 실행한다. 이후의 전체 실험 명령을 실행하면 해당 결과 CSV를 덮어쓴다.

```bash
python -m pip install -r src/series/requirements.txt
python src/prior/inputs.py
python src/prior/inputs.py extra
python src/prior/check.py
```

새 20종 및 추가 12종 전체 실행은 다음과 같다. 단변량과 다변량은 별도 프로세스에서도 실행 가능하다. 측정 환경과 동시 실행 부하에 따라 시간이 달라진다.

```bash
python src/prior/evaluate_prior.py multi uni
python src/prior/report.py
python src/prior/conditional.py multi uni report
python src/prior/engineering.py
python src/prior/reuse.py
python src/prior/check.py
```

94종의 메타 학습표 생성부터 재실행하는 경우 아래 명령을 독립 평가 전에 실행한다. 11H의 고정식 시간 재측정도 포함한다.

```bash
python src/cycle2/uea.py
python src/cycle2/holdout.py
python src/series/dataio.py g h u transfer
python src/prior/archive_files.py
python src/prior/learn.py
python src/prior/develop.py
python src/prior/repeat.py
```

[실험 원표](../../results/11i-k)에서 history는 과거 94종의 훈련 정보, cv는 과제군별 검증, development는 추천 개수 선택에 쓴 개발 점수다. multi와 uni는 11K의 원시 측정, comparison은 공개 방법을 붙인 표, summary는 비교 대상별 통계다. l_ 접두사는 추가 검증, engineering은 분리형 학습·예측, repeat는 공분산 고정식, reuse는 추천 트리 준비 비용을 담는다.
