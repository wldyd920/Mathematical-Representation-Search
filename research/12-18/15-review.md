# 15 · 수식과 모델 구조를 구분할 수 있나?

[전체](README.md) · 2026-12-28 KST 선행 검토

**선행 연구에서 이미 가능한 일**은 여러 시계열 표현을 섞고, 커널의 합·곱을 탐색하고, 사례별로 전문가의 가중치를 바꾸는 것이다. 이번에는 같은 입력, 같은 특성 추출 결과와 같은 분류기를 유지하고 연결 구조만 학습할 때 생기는 효과를 측정한다.

| 질문 | 대조한 일차 자료 및 설계에 반영한 내용 |
|---|---|
| 어디까지가 기존 구조 탐색인가? | [Duvenaud 등](https://proceedings.mlr.press/v28/duvenaud13.html)의 가산·곱 커널 탐색, [BOSOT](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ff7373914a96956f2a7cacbdf3b0b8d8-Abstract-Conference.html)와 [커널 문법 생성 코드](https://github.com/boschresearch/bosot/blob/4747113fd176d33e75025ca116e8adc2f488699e/bosot/kernels/kernel_grammar/kernel_grammar_candidate_generator.py)가 있다. 시계열의 [다변량 신경망 구조 탐색](https://ecml-aaltd.github.io/aaltd2023/papers/Designing_a_New_Search_Space_for_Multivariate_Time_Series_Neural_Architecture_Search___AALTD__ECML_PKDD_%20%2832%29.pdf), [커널 기반 AutoML](https://www.sciencedirect.com/science/article/pii/S0950705126009378)도 있다. 마지막 연구는 공개 초록까지 확인했다. |
| 무엇을 고정해야 하나? | [MultiRocket 논문](https://arxiv.org/abs/2102.00457)과 [저자 코드](https://github.com/ChangWeiTan/MultiRocket/blob/3ccaa4f8ed11769b904af885e17018c39c89a2ac/multirocket/multirocket.py)는 여러 요약값·차분을, [HYDRA 논문](https://arxiv.org/abs/2203.13652)과 [다변량 구현](https://github.com/angus924/hydra/blob/144bb7aa3186654042f00f36b078370c620acb06/code/hydra_multivariate.py)은 필터 경쟁을 사용한다. [QUANT 논문](https://arxiv.org/abs/2308.00928)과 [구간 코드](https://github.com/angus924/quant/blob/f3907f7e531b6a304e3c54310869a0023a9e0fd6/code/quant.py)는 파형과 주파수 등의 구간 분위수를 쓴다. 이들 원리를 이용한 자체 입력층을 모든 구조에 공유한다. |
| 강한 공개 대조는? | [MR-Hydra 구현](https://github.com/aeon-toolkit/aeon/blob/bad0c718b18e161ecbeccf2a73d985ee7325c9c4/aeon/classification/convolution_based/_mr_hydra.py)과 [Multiverse 평가 자료](https://github.com/aeon-toolkit/multiverse), [저자 공개 결과](../../results/12-18/references.csv)를 대조했다. 내부 구조 실험에는 고정 결합, 원분할 성적 대조에는 실제 공개 방법을 쓴다. |
| 최신 강한 방법들은? | [TIGER](https://arxiv.org/abs/2610.06156)는 UCR 142종에서 6개 방법 중 정확도 등 평균 선두를 보고했다. [CADENCE](https://arxiv.org/abs/2609.35929)는 다른 109종, [MASHT](https://arxiv.org/abs/2607.19234)는 [사전학습 모델](https://github.com/joschac/masht/blob/df5314b7d55dc7199e669c18be5f7e19b5496230/masht.py)을 사용한다. [TS-ICL v2](https://arxiv.org/abs/2612.13610)의 [공식 128종 30분할 표](https://github.com/edf-lab/ts-icl/blob/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/ucr/reference/tsicl_v2_ucr_30_resamples.csv)와 [0번 분할 정의](https://github.com/edf-lab/ts-icl/blob/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/ucr/tsicl_ucr.py)도 확인했다. 109·128·142종의 평균을 한 순위로 합치지 않는다. |

후속 평가, 공개 저장소와 정정 공지를 검색한 범위에서 위 연구들이 **같은 훈련 내 분할과 같은 입력층**으로 연결 효과를 분리한 공통 리더보드는 확인하지 못했다. 미공개 정정 부재를 보장하지 않는다. [출처 감사 정정](provenance.md) 이후 집계를 사용한다. 개발 실험은 최고 기록의 근거가 될 수 없으며, 출처가 독립적인 시험과 전처리 일치 확인은 18단계에서 다룬다.
