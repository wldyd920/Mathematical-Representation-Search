# 25 · 공개 성적의 분할 일치 검사

[최종 평가 규칙](25-plan.md) · [원문 대조](19.md) · 2026-12-29 KST · MRS 시험 정답 연결 전

[MONSTER](https://github.com/Navidfoumani/monster/tree/accc5b53d74ae5aa23b0e84de95550252ef1e982)의 다섯 분할과 [Meta-Learning Gap](https://arxiv.org/pdf/2512.06666#page=15)에서 일부 이름과 표본 수가 겹친다. 논문 수치를 확인한 뒤 추가한 외부 비교 감사다. MRS의 주 모델·기준표·데이터셋·예산은 바꾸지 않는다.

1. 겹치는 CrowdSourced, FordChallenge, STEW, Tiselac, USCActivity를 전부 확인한다. MONSTER의 [공식 로더](https://github.com/Navidfoumani/monster/blob/accc5b53d74ae5aa23b0e84de95550252ef1e982/src/data_loader.py)대로 0번 시험 인덱스와 그 여집합을 쓴다. 기본 평가와 다른 분할들의 평균은 직접 대조에서 제외한다.
2. MRS 9종의 예측 공개가 끝나야 라벨을 연결한다. 가능하면 양쪽 원본 입력의 차원·순서·수치와 클래스 대응까지 검사한다. 표본 수만 맞는 경우, 수치 정밀도 또는 집계가 다른 경우를 구분한다. 비교 논문이 공개한 예측 파일이 있으면 원 논문의 집계도 검산한다.
3. 이 대조는 [Multiverse](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/docs/evaluation.md) 0번 성적표와 구분한다. 같은 시험 문제를 확인해도 훈련 예산과 전처리가 다르면 알고리즘 자체의 인과적 우열로 해석할 수 없다. 추가 비교를 근거로 시험 점수를 다시 최적화하지 않는다.
