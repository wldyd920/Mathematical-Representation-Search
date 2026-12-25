# 03단계 재현 방법

[연구 결과](../../research/03-data-understanding/README.md) · [자료 출처와 출력 열](../../results/phase03/README.md)

저장소 루트에서 실행한다. Python 3.10.14, NumPy 1.26.4, SciPy 1.13.0, pandas 2.2.2, scikit-learn 1.4.1.post1, Matplotlib 3.8.4 환경을 사용했다. 원자료는 운영체제 임시 폴더 아래 `mrs-public-phase03-v1`에 다운로드한다. 캐시가 있어도 저장된 SHA-256과 대조한다. 새로 실행하면 `results/phase03`의 같은 이름 결과표를 다시 쓴다.

```sh
python -m pip install numpy==1.26.4 scipy==1.13.0 pandas==2.2.2 scikit-learn==1.4.1.post1 matplotlib==3.8.4 requests
python src/phase03/sources.py
python src/phase03/study.py
python src/phase03/extra.py
python src/phase03/followup.py
python src/phase03/aggregate.py
python src/phase03/controls.py
python src/phase03/dow.py
python src/phase03/timing.py
python src/phase03/checks.py
python src/phase03/chart.py
```

- 실행 전 `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`를 각각 2로 설정했다. GPU는 사용하지 않았다. 그림에는 맑은 고딕, AppleGothic, Noto Sans CJK KR, 나눔고딕 중 하나가 필요하다.
- [data.py](data.py)는 입력 역할과 분할을 정의한다. [representation.py](representation.py)는 변환·분리도·최근접 중심 규칙을 계산한다. [study.py](study.py)는 최초 27종의 순열 검사, 범주 재부호화, 교차검증을 수행한다.
- [followup.py](followup.py)는 자기 제외 진단을 더한다. 기존 분할은 저장된 평가 결과를 재사용하고 추가 자료는 훈련 측 선택을 먼저 고정한다. [aggregate.py](aggregate.py)는 집단을 나눠 짝지은 10,000회 재표집을 수행한다.
- [controls.py](controls.py)는 동일 입력의 과제 쌍을 생성한다. [dow.py](dow.py)는 주간 기록과 분기 경계를 검사한다.
- [checks.py](checks.py)는 파일 59개의 무결성, 명시적으로 한 행씩 제외한 계산과 거리 보정의 일치, 분리도 공식, 전처리, 선택의 재계산, 순열 불변성 및 주가 열의 허용 목록을 확인한다. 중복과 소표본 민감도 표도 생성한다.
- [timing.py](timing.py)는 전처리를 포함해 훈련에서 여섯 후보를 평가하는 시간만 비교한다. 코드 첫 실행과 파일 로딩은 제외한다. 기기와 부하에 따라 시간이 바뀐다. [chart.py](chart.py)는 CSV에서 비교 그림을 만든다.

동일 환경의 별도 임시 디렉터리에서 재실행해 시간 전용 표와 `_ms` 열을 제외한 20개 CSV의 모든 값을 대조했다. 계산 시간을 다시 비교하려면 같은 장치에서 `timing.py`를 실행한다.
