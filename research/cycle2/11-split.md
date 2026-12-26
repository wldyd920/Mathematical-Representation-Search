# 독립 평가 자료 사전 지정

05의 기존 훈련 원천과 SelF-Rocket 표 1에 없는 UCR 기본 분할 12종을 고정한다. 출처는 [TSML 저장소](https://github.com/time-series-machine-learning/tsml-repo)에서 연결한 Zenodo이며 고정 길이 단변량 신호를 대상으로 한다. 관련 주제나 같은 아카이브라는 공통점이 남아 있다.

| 과제 | Zenodo | 과제 | Zenodo |
|---|---:|---|---:|
| Haptics | 11197538 | InlineSkate | 11197575 |
| InsectWingbeatSound | 11197635 | Mallat | 11197731 |
| MedicalImages | 11197752 | SemgHandMovementCh2 | 11198197 |
| ShapeletSim | 11198235 | SwedishLeaf | 11198315 |
| TwoPatterns | 11198356 | UWaveGestureLibraryX | 11198374 |
| Wine | 11198391 | Worms | 11198402 |

선택 기준은 미사용·계열 중복 최소화·길이 및 계산 가능성이다. 점수에 따른 교체를 금지한다. 파일 해시를 대조하고 내부 훈련 중복과 공식 시험 중복을 따로 센다. 기본 분할은 그대로 유지하고 중복 과제 제외 민감도도 본다. 지금은 파일만 준비한다. 07~10이 끝나면 최종 규칙을 추가 공개하고 그 뒤에 한 번 채점한다.

주 비교는 사전에 정한 MRS 규칙과 11B 고정 분류기의 12종 평균 정확도 차이다. 95% 짝지은 과제 부트스트랩 10,000회 구간과 승무패를 보고한다. +0.5%p 이상이고 구간 하한이 양수일 때 우위로 본다. 혼합 PPV 및 동일 과제의 공개 HC2·MR-Hydra 기본 분할도 비교한다. 공개 대조의 연산 예산은 다르다. 일부 과제의 승리만으로 세계 최고를 주장하지 않는다.
