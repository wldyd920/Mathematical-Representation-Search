# 02단계 재현 방법

[연구 내용](../../research/02-mathematical-representation/README.md) · [기록한 결과](../../results/phase02/README.md)

Windows에서 Python 3.10.14, NumPy 1.26.4, SciPy 1.13.0, pandas 2.2.2, PyTorch 2.2.2, Matplotlib 3.8.4로 실행했다. Ryzen 7 3700X, RAM 32 GB에서 CPU 연산 스레드 최대 2개로 계산했다. GPU 커널을 호출하지 않았다. 원문 PDF, 로그인, 벤치마크 파일 다운로드, 모델 체크포인트는 필요 없다. 측정 시간은 기기와 동시 작업에 따라 달라진다.

저장소 루트에서 실행한다. 첫 명령은 게시된 CSV 행·분할·그룹과 집계를 확인하고 한국어 글꼴이 있으면 그림을 다시 만든다.

```sh
python src/phase02/report.py
```

### 실험 전체 다시 실행

아래 순서는 결과표를 같은 경로에 다시 쓴다. 원래 측정 시간을 보존하려면 별도 복제본에서 실행한다. 신경망은 처음부터 훈련한다. 시드 17·37·97과 추가 시험별 시드는 코드에 고정했다. Python 패키지 버전과 BLAS 구현에 따라 부동소수점 차이가 있을 수 있다.

```sh
python src/phase02/grammar.py
python src/phase02/geometry.py
python src/phase02/invariance.py
python src/phase02/learn.py
python src/phase02/operators.py
python src/phase02/decode.py
python src/phase02/deferred.py
python src/phase02/replication.py
python src/phase02/identify.py
python src/phase02/selection.py
python src/phase02/routing.py
python src/phase02/hybrid.py
python src/phase02/interaction.py
python src/phase02/audit.py
python src/phase02/report.py
```

### 구현 지도

| 파일 | 역할 |
|---|---|
| [common.py](common.py) · [functions.py](functions.py) | 자원 설정, RMS 정규화 오차, 통계, 분석적 함수·도함수·적분과 절점 표현 |
| [grammar.py](grammar.py) | 2변수 수식 집단 생성, 동치 검사와 반복 계산 공유 |
| [geometry.py](geometry.py) · [invariance.py](invariance.py) | 대조 학습과 기하 거리, 정렬, 학습 가능한 곡률·가중치 |
| [learn.py](learn.py) · [operators.py](operators.py) | 신경망 대조군, 수치 연산과 미분 행렬, 대수 법칙, 반복과 비용 |
| [decode.py](decode.py) · [audit.py](audit.py) | 문법 복원, Nguyen 함수 보간, 유한 후보 탐색, 메모리와 독립 수치 검산 |
| [deferred.py](deferred.py) · [replication.py](replication.py) | 저장량을 맞춘 합성, 다른 위상과 함수에서 재검증 |
| [identify.py](identify.py) · [selection.py](selection.py) | 시연 예시의 선택과 연산자 차수 학습 |
| [routing.py](routing.py) · [hybrid.py](hybrid.py) · [interaction.py](interaction.py) | 점별 응답과 전체 혼합, 두 위치의 곱과 반례 |
| [report.py](report.py) | 게시 결과 점검과 시각화 |

### 버전과 검증

최초 비교의 시드와 분할은 유지했다. 수정한 복원기의 실패 사례는 `naive` 열 값으로 보존했다. 최종 곱셈 대조는 정답과 동일한 평가점에서 항등 함수의 복원 오차를 먼저 확인한다. 계산 중간 파일이나 사용자 데이터는 포함하지 않았다. 연구용 테이블의 각 행은 설정별 요약일 수 있으므로 행 수를 실험이나 독립 표본 수로 해석하지 않는다.
