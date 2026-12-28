# MRS · 계산 그래프로 시계열 분류기를 설계하기

[연구 결과](../../research/19-25/README.md) · [재현 안내](reproduce.md) · [생성할 수 있는 수식](../../results/19-25/22/grammar.csv)

훈련 데이터와 클래스 라벨을 주면 16개 후보의 **계산 순서, 수식, 예상 정확도, 예상 소규모 훈련 비용**을 계산한다. 가장 높은 순위의 프로그램을 실제 분류기로 훈련해 새 표본을 예측할 수 있다. 사전학습만 한 A와 18개 원천의 결과를 추가로 학습한 D를 제공한다.

[실제 계산식과 피드백 사례](../../research/19-25/example.md) · [후보 추출에 따른 차이](../../research/19-25/25-stability.md)

### 준비

저장소를 내려받은 뒤 최상위 폴더에서 실행한다. Python 3.10, CPU로 사용할 수 있다. 파일에 포함된 [A](A.npz)와 [D](D.npz)는 학습한 수치 배열이다. 학습에 사용한 원자료와 인터넷 연결은 추천 시 필요 없다.

```powershell
python -m pip install -r src/graphmrs/requirements.txt
```

훈련 배열과 별도 예측 입력을 다음 형식으로 저장한다. 아래 예시는 실행을 확인하기 위한 난수 자료다.

```python
import numpy as np

rng = np.random.default_rng(25)
X = rng.standard_normal((120, 3, 64), dtype=np.float32)
y = (X[:, 0, :16].mean(1) > 0).astype(int)
np.savez("train.npz", X=X, y=y)
np.save("query.npy", rng.standard_normal((12, 3, 64), dtype=np.float32))
```

- X는 (사례, 채널, 시점) 또는 (사례, 시점) 형태의 실수 배열이다. 길이와 채널 순서가 일정해야 한다. y는 각 사례의 클래스 하나를 담은 숫자 또는 문자열 배열이다. 객체 배열은 사용하지 않는다.
- 분할은 사용자가 정한다. 같은 사람, 같은 장비, 연속 구간이 훈련과 시험을 넘나들면 실제 적용 성능을 과대평가할 수 있다.
- 결측값은 각 사례의 같은 채널에서 시간축으로 보간하고 전부 결측이면 0으로 둔다. 균등 간격으로 최대 24채널, 512시점을 남긴다. 20시점보다 짧으면 가장 가까운 값을 반복한다.

### 실행

```powershell
python src/graphmrs/mrs25.py train.npz design_only --state D
python src/graphmrs/mrs25.py train.npz fitted_D --query query.npy --state D
python src/graphmrs/mrs25.py train.npz fitted_A --query query.npy --state A
```

출력 폴더는 새 이름을 사용한다. 첫 명령은 구조만 정한다. 뒤 두 명령은 훈련과 예측을 포함한다. 결과는 각 폴더의 `design.json`과, 예측 입력이 있는 경우 `predictions.npy`다. 출력된 라벨은 원래 훈련 클래스의 값이다. 훈련된 과제별 분류기는 파일로 저장하지 않는다.

| JSON 키 | 의미 |
|---|---|
| program, formula | 선택된 코드와 축약식 |
| instructions | 노드 번호, 연산자, 입력 노드, 매개변수 키 |
| candidates | 16개 후보의 순위, 별도 선택 점수, 예상 정확도(0~1), 소규모 비용 |
| fit_rows | 실제 분류기 훈련 행 수. SVM은 4,096, 트리 계열은 16,384까지 사용 |

### 해석 범위

[프로그램](programs.py)의 연산과 설정은 1,024개 조합으로 제한했다. 축약식에 생략된 표준화, 차원 제한, 필터·트리 수, 매개변수는 [실행 코드](execute.py)에서 확인할 수 있다. 점수는 예측기가 약 256행 이하의 적합으로 배운 값이다. 큰 자료에서 확장 설정으로 훈련한 정확도를 보장하지 않는다. 기본 난수 2501에서는 후보 추출의 영향도 크다. 예측 대상의 정답을 보며 난수를 고르지 않는다.

[추론 코드](mrs25.py) · [모의 입력 검사](test_deploy.py) · [결과를 되돌려 학습하는 코드](feedback.py) · [기존 17단계 분류기](../mrs/README.md)
