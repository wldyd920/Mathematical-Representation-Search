# 새 시계열로 모델 만들기

[새 자료 30종의 결과](../../research/12-18/18.md) · [모델 설계](../../research/12-18/17.md) · [후보별 차이](../../research/12-18/17-scale.md) · [언제 믿을 수 있나?](../../research/12-18/17-forecast.md) · [전체 연구 계획](../../research/overview.md#전체-연구-계획)

**라벨이 있는 같은 길이의 시계열 분류**를 지원한다. 8개 후보를 모두 학습하는 대신 축소한 식의 반응으로 하나를 고른다. 선택한 수식, 모델과 다시 학습할 수 있는 코드를 새 폴더로 저장한다. 사용 데이터가 외부로 전송되지 않는다.

**어느 정도 믿을 수 있나?** 새 30종의 평균 정확도는 추천 79.22%, 미리 정한 고정식 `wide_radial_C` 80.22%였다. 예상 정확도가 100%로 표시돼도 실제 적중률을 보장하지 않는다. [추천이 고정식에 뒤진 이유](../../research/12-18/18-explanation.md)를 참고하고 내 자료의 검증용 분할에서 확인한다.

### 처음 실행하기

저장소 최상위에서 Python 3.10의 별도 환경을 사용한다. 훈련·추론에는 NumPy, SciPy, Numba와 그 의존성만 필요하다. 실험 자료 전체나 GPU를 준비할 필요는 없다.

```shell
python -m pip install -r src/mrs/requirements.txt
python src/mrs/example.py example-run
python example-run/predict.py example-run/example-query.npy predictions.npz
python example-run/retrain.py example-run/example-train.npz refit.npz
```

[예제](example.py)는 합성 파형을 사용한다. 처음 실행할 때 Numba 컴파일 시간이 추가될 수 있다. 기존 파일이나 폴더는 덮어쓰지 않으므로 다시 실행할 때는 새 이름을 쓴다.

### 내 데이터로 사용하기

`train.npz`에 `X`와 `y`를 저장한다. 입력은 `(사례 수, 시간 길이)` 또는 `(사례 수, 채널 수, 시간 길이)`이다. `y`는 사례마다 하나씩인 1차원 숫자 또는 유니코드 문자열 배열이다. 새 입력은 원래와 채널 수·순서와 길이가 같아야 한다.

```python
import numpy as np

np.savez("train.npz", X=X_train, y=np.asarray(y_train, dtype=str))
np.save("query.npy", X_query, allow_pickle=False)
```

```shell
python src/mrs/mrs.py train.npz my-model
python my-model/predict.py query.npy my-results.npz
```

| 파일 | 읽는 법 |
|---|---|
| `my-model/formula.json` | 선택한 식, 경로별 비중, 클래스 순서, 후보별 예상 정확도·시간과 구간 |
| `my-model/model.npz` | 필터, 정규화 정보, 실제 계수와 재사용할 수치 상태 |
| `my-model/predict.py`, `retrain.py` | 저장한 모델로 추론하거나 새 훈련 자료로 선택부터 다시 실행하는 코드 |
| `my-results.npz` | `labels`는 예측 라벨, `scores`는 각 클래스 결정 점수다. 확률로 해석하지 않는다. |

### 파이썬에서 직접 호출하기

```python
import sys
import numpy as np
sys.path.insert(0, "src/mrs")
from mrs import MRSClassifier

with np.load("train.npz", allow_pickle=False) as train:
    model = MRSClassifier().fit(train["X"], train["y"])
print(model.recipe_, model.formula_, model.report_["forecast"])
print(model.predict(np.load("query.npy", allow_pickle=False)))
model.save("fitted.npz")
restored = MRSClassifier.load("fitted.npz")
```

* `recipe="auto"`는 미리 학습한 선택기를 쓴다. `recipe="direct"`는 같은 축소 실험에서 적중률이 가장 높은 후보를 고른다. 개발 자료에서 두 방식의 차이는 불명확했다. 고정식과 직접 선택은 `fit(..., include_estimates=False)`로 불필요한 예측 계산을 생략할 수 있다.
* `base_R`, `base_RH`, `base`는 각각 필터만, 두 종류 필터, 구간 분포와 채널 관계를 포함한 네 경로다. `wide_R`, `wide_RH`, `wide`는 계산 규모를 키운다. `wide_C`는 대역별 공분산을, `wide_radial_C`는 비선형 거리도 추가한다.
* 사례 내 결측을 보간하고 최대 24채널·2,048시점을 등간격으로 읽는다. 훈련 수 1,536개를 넘으면 나머지 사례와 정답도 최종 회귀에 반영한다. 훈련 자료는 모델 선택 전에 별도의 검증·시험 자료와 분리한다.
* 정확도와 시간은 [개발 자료에서 학습한 추정치](estimates.json)다. 특히 훈련 768건을 넘는 자료, 분포나 하드웨어가 다른 환경에서는 오차가 커질 수 있다. 시간 예측은 특징 적합과 후단 비용을 근사하고 선택·추론 비용은 포함하지 않는다.
* 거리 혼합 모델은 기저로 쓴 사례의 **변환된 특징**도 보관한다. 민감한 자료를 사용했다면 공개 전에 저장 폴더를 확인한다. 코드를 실행하는 배포물은 신뢰하는 출처에서만 받는다.

[12–18 실험 재현](reproduce.md) · [분류기 코드](mrs.py) · [오프라인 검사](test_mrs.py) · [이전 11K 사용법](../prior/README.md)
