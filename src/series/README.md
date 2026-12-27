# 11D–11H · 시계열 수식 탐색과 재현

[결과와 한계](../../research/11d-h/README.md) · [훈련 코드](series_model.py) · [검산](check.py)

## 내 데이터로 학습하기

저장소 루트에서 실행한다. `x_train`과 `x_test`는 (표본, 채널, 시간) 또는 (표본, 시간) 형태다. 시간 길이는 10 이상이다. 채널 수, 시간 길이, 채널 순서를 맞추고 결측치가 없는 유한 실수를 넣는다. `y_train`은 표본마다 숫자 또는 문자열 하나로 구성한다.

```python
import sys
sys.path.insert(0, "src/series")
from series_model import SeriesSearch

model = SeriesSearch().fit(x_train, y_train)
print(model.formula[:3])
model.save("trained.npz")
result = SeriesSearch.load("trained.npz").predict(x_test)
```

학습할 때 훈련 자료로 구조·릿지 계수·가중치를 정한다. 예측할 때 수식 탐색을 반복하지 않는다. 훈련 자료로 정규화와 특징을 다시 구성하므로 표본을 묶어 넣는 편이 빠르다. 저장 파일에는 훈련 입력이 포함된다. `decision_function`은 클래스별 릿지 점수이며 보정된 확률로 해석하지 않는다. 고윳값 분해 비용은 훈련 수의 세제곱에 비례하므로 먼저 작은 문제에서 사용한다.

## 실행 방법

Python 3.10.14, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.0, scikit-learn 1.4.1.post1, psutil 5.9.8, requests 2.31.0을 사용했다. 수치 연산은 프로세스당 한 스레드로 제한했다. 별도 GPU를 사용하지 않았다. 원시 파일과 계산 캐시는 OS 임시 디렉터리 아래에 보관한다. 표의 시간과 작업 집합 크기는 컴퓨터와 캐시 상태에 따라 달라진다. 실험을 다시 실행하면 해당 CSV를 덮어쓴다.

```bash
python -m pip install -r src/series/requirements.txt
python src/cycle2/uea.py
python src/series/operators.py
python src/series/compose.py
python src/series/mix.py
python src/series/dataio.py g h u
python src/series/bench.py g h u
python src/series/compare.py g h u
python src/series/table.py
python src/series/audit.py
python src/series/check.py
```

`operators.py`와 `compose.py`의 표현을 수정하면 임시 폴더 mrs-de의 해당 npz 캐시를 무효화한 후 재실행한다. 11F는 11E의 표본별 잔차를 읽는다. 11G와 11H는 각자 원본 훈련 자료부터 계산한다. 독립 평가 시 개발 캐시를 읽지 않는다. 저장소에 이미 있는 표를 검산하고 공개 선두 사례만 재학습하려면 아래 두 명령으로 충분하다.

```bash
python src/series/dataio.py eye
python src/series/check.py
```

추가 검증은 위의 뇌파 자료와 ButtonPress, Heartbeat가 필요하다. 다음 순서로 고정한 공분산 수식과 자동 탐색을 비교한다.

```bash
python src/series/dataio.py eye transfer
python src/series/transfer.py
```

## 수식 읽는 법

| 기호 | 뜻 |
|---|---|
| P, D | 원본과 1차 차분의 국소 필터 응답이 훈련 임계값을 넘는 비율. [11B](../phase11b/local.py)에서 계승 |
| X, S | 시간 위치별 값, 채널 통계와 상관 |
| F, H, I | 로그 푸리에 크기, Haar 요약, 평균을 뺀 누적합 |
| L, C | 시차 1·2·4·8·16·32의 가능한 상관, 정규화한 행렬 로그 공분산 |
| diff, sum, unit, direction | 차분, 누적합, 표본 안의 채널별 표준화, 시점별 방향 정규화 |
| area, blocks, bands | 채널 쌍의 경로 면적과 끝점, 구간 통계, 평활 대역별 로그 공분산 |
| PDX 또는 (P+D+X) | 훈련 기준으로 스케일을 맞춘 세 커널의 평균 |
| *, cos, rbf, q | 원소별 곱, 코사인, 거리 기반 가우시안, 선형항과 원소별 제곱의 평균 |

각 특징의 표준화 기준과 임계값은 훈련 자료에서 추정한다. 커널에 대한 릿지 규제는 훈련 표본 수 × α이다. α는 10⁻⁵부터 10⁻¹까지 10배씩 비교한다. 훈련에서 만든 표현을 고정한 상태로 삭제 잔차를 계산한다. 후보가 많아지면 이 잔차도 과적합될 수 있어 새로운 데이터셋에서 따로 평가했다.

[결과 폴더](../../results/11d-h)에서 *_sources.csv는 입력 검증값, *_weights.csv는 선택한 수식, *_reference.csv는 같은 기본 분할의 공개 정확도(%), *_comparison.csv는 과제별 순위와 비교 수, *_summary.csv는 방법별 집계다. 공동 순위는 1 + 더 높은 방법 수로 기록했다. `overlap`은 훈련 입력과 값이 완전히 같은 시험 표본 수다. `peak_MiB`는 Windows에서 해당 시점까지 프로세스 최대 작업 집합이고 다른 플랫폼에서는 현재 상주 메모리다.
