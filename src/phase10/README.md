# MRS 분류기 사용법

[10단계 보고서](../../research/10-integration/README.md) · [실행 예제](example.py) · [분류기 코드](mrs.py)

저장소 루트에서 Python 3.10.14, PyTorch 2.2.2, NumPy 1.26.4, SciPy 1.13.0, pandas 2.2.2, scikit-learn 1.4.1.post1로 확인했다. GPU는 사용하지 않는다. 앞 단계의 파이썬 모듈들을 가져오므로 저장소 디렉터리를 유지한다.

```sh
python src/phase10/example.py
```

```python
import sys
sys.path.insert(0, "src/phase10")
from mrs import Classifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

x, y = load_iris(return_X_y=True)
train, test, a, b = train_test_split(x, y, stratify=y, test_size=.3, random_state=17)
m = Classifier().fit(train, a)
print(m.metadata["formula"], m.metadata["path"])
m.save("selected.npz")
loaded = Classifier.load("selected.npz")
print(loaded.predict(test))
print(loaded.predict_proba(test))
```

- 입력은 샘플이 첫 축인 배열 또는 열 순서가 고정된 표다. 정답은 클래스당 두 샘플 이상 있는 1차원 배열로 입력한다. 문자열 정답도 지원한다.
- 명목형 열은 0부터 센 열 번호를 `Classifier(categorical=[0, 3])`처럼 명시한다. 새 범주는 해당 열의 원핫 블록 전체가 0이 된다. 훈련 때와 추론 때 열의 의미와 순서를 동일하게 유지한다. 학습된 범주와 정답 이름도 파일에 저장되므로 민감 자료의 모델은 별도로 취급한다.
- 기본 방법은 `method="gp", rule="plain"`이다. 수식은 12개 중 4개를 순차 확인해 고른다. `diverse`는 거리가 먼 수식을 차례로 확인하고 `relu`는 한 수식을 유지한다. 학습 규칙으로 `fixed`, `decay`, `adaptive`, `adamw`도 선택할 수 있다.
- 기본 분할은 무작위 층화다. 미래 예측 문제에서는 외부 시험 기간을 먼저 제외하고 `validation=(훈련행번호, 검증행번호)`로 과거 구간의 경계를 직접 지정한다. 재적합은 fit에 전달된 전체 행을 사용한다. 아직 정답을 확인할 수 없는 행은 fit에 전달하지 않는다.
- 실행 중 원본 입력은 로컬에서만 처리한다. 가중치는 NPZ로 저장한다. 고정된 활성화 함수 목록으로 모델을 재구성하며 저장 파일을 코드로 실행하지 않는다.
