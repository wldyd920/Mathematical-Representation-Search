# 두 번째 주기 재현과 분류기 사용법

[계획](../../research/cycle2/plan.md) · [검증 내용](../../research/cycle2/05-results.md)

Python 3.10.14, numpy 1.26.4, pandas 2.2.2, scipy 1.13.0, scikit-learn 1.4.1.post1, requests, PyMuPDF 1.28.2를 사용했다. CPU에서 저장소 루트를 작업 폴더로 실행한다. Windows에서는 UTF-8을 권장한다. 본문 검색 없이도 저장소의 표로부터 05를 실행할 수 있다. 각 스크립트는 해당 결과 CSV를 다시 쓰므로 별도 복제본을 권장한다.

## 새 신호에서 모델 사용

```python
import sys
sys.path.insert(0, "src/cycle2")
from model import SignalSearch

model = SignalSearch().fit(x_train, y_train)
print(model.formula)
model.save("my_signal.npz")
predictions = SignalSearch.load("my_signal.npz").predict(x_test)
```

행마다 결측이 없는 동일 길이의 단변량 신호를 한 개씩 넣는다. 길이는 10 이상, 클래스는 2~128개다. 훈련과 예측의 열 수를 맞춘다. 훈련 표본 수에 대해 제곱 크기의 커널과 변환된 훈련 자료를 보관하므로 작은 과제에 적합하다. 저장한 모델은 원자료와 마찬가지로 비공개 관리한다. 코드 배포용 분류기는 계산 단순화를 위해 추론 시 미선택 분기도 변환한다.

## 특징과 탐색

입력을 행별 표준화하고 원본과 1차 차분을 만든다. 11B에서 정의한 84개 길이 9 필터와 최대 5개 간격을 사용한다. 각 간격의 훈련 창 최대 4,096개에서 25·50·75% 문턱을 정한다. 문턱을 뺀 반응에 다음 식을 적용한다.

| 비트 | 원본과 차분에서 각각 계산하는 연산 |
|---|---|
| 0, 5 | PPV. 양수 위치의 비율 |
| 1, 6 | ZC. 이웃한 양수 여부가 바뀐 비율 |
| 2, 7 | MPV. 양수만의 평균, 없으면 0 |
| 3, 8 | MIPV. 양수 위치의 평균을 0~1로 정규화, 없으면 −1 |
| 4, 9 | LSPV. 최장 양수 구간 길이를 전체 길이로 나눈 값 |

선택 비트를 합친 정수가 mask다. 예컨대 33은 원본 PPV와 차분 PPV의 결합이다. 각 분기의 열을 훈련 기준으로 표준화해 선형 커널을 구한다. 상수가 아닌 열 수로 나누고 선택한 커널을 평균한다. 커널의 요소별 제곱을 섞을지와 릿지 강도를 삭제 잔차로 결정한다. 04C에서는 고정 0.1을 사용했다. 원래 11B는 문턱 시드와 커널 배율이 달라 mask 1과 동일하지 않다.

## 실행 순서

```sh
python src/cycle2/evidence.py
python src/cycle2/bank.py 48
python src/cycle2/predict.py
python src/cycle2/search.py
python src/cycle2/structure.py
python src/cycle2/model.py
python src/cycle2/holdout.py
python src/cycle2/independent.py
python src/cycle2/transfer.py
python src/cycle2/absolute.py
python src/cycle2/uea.py
python src/cycle2/multi.py
python src/cycle2/multi_compare.py
python src/cycle2/leaderboard.py
python src/cycle2/check.py
```

- 논문 검색을 재현할 때만 별도로 `python src/cycle2/literature.py discover scan 40`, 그 뒤 `python src/cycle2/literature.py scan 200`을 쓴다. 새 검색은 arXiv 갱신으로 달라질 수 있다. 논문별 기록은 저장소의 index, shortlist, screen 순으로 남아 있다. 현대식 ID를 문자열로 읽는다. 화면 판독과 검수는 별도 절차다. 검수한 원문은 papers.csv 해시가 고정돼 있다.
- 기존 공개 자료는 phase03과 phase11, phase11b의 파일별 URL 및 해시를 이용한다. 독립 평가에는 held_files.csv와 phase11/reference_sources.csv를 쓴다. Zenodo와 저자 저장소가 필요하다. 임시 폴더 mrs-public-phase03-v1, mrs2-independent, mrs2-literature, mrs2-kernels에 재사용 가능한 자료가 놓인다. PDF 텍스트를 보존하지 않아도 파생 자료를 분석할 수 있다.
- 04C는 이전 단계 훈련 자료에서 1회 분할했다. 05의 원천 분리에는 사전에 정의한 이름 계열 규칙을 사용했다. 출처가 문서화되지 않은 연관 자료까지 독립으로 증명한 것은 아니다. 전수 탐색은 train과 validation 커널을 함께 캐시하고 선택에는 train만 쓴다.
- 독립 평가에서 시간 열은 탐색, 전체 훈련·시험 특징 생성, 여러 대조군의 풀이 합계, 11B를 구분한다. 시험 시점의 성능과 계산 시간은 구별한다. 동시 실행·디스크 캐시와 BLAS 환경에 따라 실측 시간은 달라진다.

## 다변량 후속 실험

`from multi import classify`로 불러온 뒤 `pred, choices, timing = classify(x_train, y_train, x_test)`를 실행한다. NumPy 배열의 축은 표본, 채널, 시점 순서다. 각 채널의 길이는 10 이상이며 결측이 없어야 한다. `pred["MRS"]`가 주 모델의 분류 결과다. `choices["MRS"]`는 훈련 삭제 잔차 평균 제곱, 마스크, 2차 구조 사용 여부, 규제 배수 순서다. 이 후속의 마스크 정의는 앞선 단변량과 다르다.

1. 비트 0은 각 채널에 원래 11B의 변환을 적용해 연결한 PPV다. 비트 1은 채널별 차분에 같은 변환을 적용한다.
2. 비트 2는 같은 위치끼리 비교하는 파형, 비트 3은 채널의 평균·표준편차·최솟값·최댓값·차분의 표준편차와 채널 쌍의 상관계수다. 네 분기 모두 훈련 집합의 열마다 표준화한다.
3. 각 분기의 훈련 그램 행렬을 평균 대각으로 나눠 크기를 맞춘다. 비어 있지 않은 15가지 평균과 2차 결합을 포함해 30개 행렬을 만든다. 고유분해를 한 번씩 수행하고 다섯 가지 규제 값을 비교한다. 최종 결정은 훈련 라벨과 훈련 커널만 사용한다. 행렬 계산이 필요한 방법이며 훈련 전 예측기와 구분한다.
4. `B11multi`는 채널별 11B 특징을 그대로 연결하고 원래 규제 규칙을 적용한 대조군이다. 나머지 두 대조군은 규제 범위만 줄이거나 네 분기를 모두 고정한 경우다. `multi_compare.py`에서 추가한 공개 결과는 외부 참고값이다.
