# MRS 재현 방법

[17단계 통합 분류기 · 설치, 예제, 내 데이터에서 실행](mrs/README.md) · [12–18 실험 재현과 독립 검산](mrs/reproduce.md)

[11I–11L 수식 추천기 학습 및 재사용](prior/README.md)

[11D–11H 시계열 수식 탐색기 훈련, 저장, 독립 검산](series/README.md)

[두 번째 연구 주기 재현 및 단변량·다변량 분류기 사용법](cycle2/README.md)

## 첫 연구 주기 05–11B

[전체 연구](../README.md) · [연구별 계획과 검토](../research/README.md) · [통합 분류기 사용법](phase10/README.md)

저장소 루트에서 실행한다. Python 3.10.14, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.0, scikit-learn 1.4.1.post1, PyTorch 2.2.2를 사용했다. PyTorch는 CPU에서 실행한다. 인터넷 연결은 원자료와 공개 대조군을 다시 받을 때 필요하다. 이전 단계의 결과 CSV는 저장소에 포함되어 있다.

```sh
python -m pip install torch==2.2.2 numpy==1.26.4 scipy==1.13.0 pandas==2.2.2 scikit-learn==1.4.1.post1 requests
python src/phase03/sources.py
python src/phase03/extra.py
python src/phase05/bench.py
python src/phase05/predict.py
python src/phase06/search.py
python src/phase06/verify.py
python src/phase07/network.py
python src/phase07/compare.py
python src/phase08/rules.py
python src/phase08/review.py
python src/phase09/resolution.py
python src/phase10/example.py
python src/phase10/development.py
python src/phase11/fetch.py
python src/phase11/reference.py
python src/phase11/evaluate.py
python src/phase11/assessment.py
python src/phase11b/download.py
python src/phase11b/test_local.py
python src/phase11b/study.py
python src/phase11b/review.py
python src/phase11b/classifier.py
python src/check_results.py
```

### 해석과 재실행 주의점

- 05는 [04의 실험표](../results/phase04/pairs.csv)를 읽는다. PDF부터 재구축할 경우 [04 재현 절차](phase04/README.md)를 따른다. 05~10에서 사용한 35개 데이터의 출처는 [03 목록](../results/phase03/README.md)에 있다.
- 05~08의 주 선택 지표는 같은 훈련 분할에서 다시 나눈 내부 검증 결과다. 09는 07의 반복 기록을 사용한다. 10의 개발 평가는 기존 평가 부분을 사용한다. 11과 11B는 서로 다른 새 원천에서 실행한다.
- 11의 선행 비교는 [저자 제공 분할 0](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/tree/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62/results/best)을 읽는다. [11B](phase11b/download.py)도 같은 자료 버전을 쓴다. 학습 비용 비교는 자체 측정 방법끼리만 가능하다.
- 실행하면 해당 단계의 CSV를 다시 쓴다. 성적과 시드, 후보 매핑은 고정했다. 시간은 기기와 부하에 따라 달라진다. 훈련 시간을 입력으로 사용하는 06의 시간 제한 재생도 달라질 수 있다. 예산과 정확도는 서로 바꿔 해석하지 않는다.
- 각 자료의 클래스별 표본 수와 내부 검증 크기가 다르다. 원천 단위 95% 구간은 반복 초기값만을 독립 시행으로 센 구간이 아니다. 전체 모집단 우위나 장래 성능을 보장하지 않는다.
