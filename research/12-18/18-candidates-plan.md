# 18 · 공개 비교표에서 앞선 기록의 안정성 확인

[추가 검증 결과](18-candidates.md) · [원래 평가 규약](18-plan.md) · [본 결과](18.md) · [앞선 기록 검토](18-audit.md) · [공개 분할 14종](18-repeat-plan.md)

2026-12-28 KST. 원래 분할 성적을 확인한 다음 정한 **탐색적 보충 검사**다. 30종에서 결과가 좋았던 3종만 골랐다. 새 주 검정이나 독립 평가로 세지 않는다. 17단계의 수식·가중 규칙·후보·추천기를 그대로 쓴다.

## 어떤 선행 결과를 더 확인했나?

* [UCDHE-Rowing-MC](https://zenodo.org/records/18510948)는 54명의 조정 운동 동작을 다섯 범주로 분류한다. [Multiverse 14~16쪽](https://arxiv.org/pdf/2603.20352#page=14)과 [원 연구 8~9쪽과 21쪽](https://arxiv.org/pdf/2507.21018#page=21), [논문 코드](https://github.com/MSD-IRIMAS/DeepRehabPile/tree/f7e4d81502a668bfc2c126105777f328b6259d8c)를 확인했다. 저자는 피험자를 분리한 5개 분할을 제공했다. [공개한 앙상블 정확도](https://github.com/MSD-IRIMAS/DeepRehabPile/blob/f7e4d81502a668bfc2c126105777f328b6259d8c/results/accuracy_ensemble.csv)에서 이 과제의 9개 방법 중 분할 평균 최고는 LITEMV 77.92%다. [SCALE](https://arxiv.org/pdf/2609.00093#page=32)의 훈련 불균형 조정 실험은 원래 훈련 전체를 쓰는 조건과 구분한다.
* 기본 분할에서 [PatchMTSC](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse/PatchMTSC/PatchMTSC_accuracy.csv)는 365/440이었다. 저자 [논문](https://www.sciencedirect.com/science/article/pii/S0950705125019616)과 [벤치마크 구현](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/multiverse/classification/_patchmtsc.py), [검증 손실 선택 방식](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/multiverse/classification/_torch_base.py), [실행 규약](https://github.com/aeon-toolkit/multiverse/blob/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/docs/evaluation.md)을 검토했다. 표에 쓰인 장비·체크포인트·전체 설정은 확인되지 않았다. 같은 코드의 로컬 기본값과 저자 공개 성적을 따로 표시한다.
* [EigenWorms](https://zenodo.org/records/11206196)는 [이미 더 높은 기록이 있다](18-audit.md). 원래 분할이 바뀔 때와 훈련·시험 간 동일 입력을 뺄 때 모두 확인한다. [TactileTextureRecognition](https://zenodo.org/records/18500187)은 [Multiverse 21~22쪽](https://arxiv.org/pdf/2603.20352#page=21)에 따르면 로봇이 한 표면에서 기록한 긴 신호를 2초씩 자른 21종 과제다. 배포 파일에서는 원래 녹화 번호가 확인되지 않아 동일 기록이 분할에 걸친 가능성을 배제할 수 없다. 100% 동률은 새 표면·로봇의 성적을 보장하지 않는다.

## 피험자가 달라져도 1건 차이가 유지되는가?

1. 원 연구의 [공식 배포 코드](https://github.com/MSD-IRIMAS/DeepRehabPile/blob/f7e4d81502a668bfc2c126105777f328b6259d8c/datasets/get_datasets.sh)가 가리키는 [5개 분할](https://maxime-devanne.com/datasets/RehabPile/UCDHE_clf_mc/Rowing/)을 사용한다. 입력·라벨·피험자 파일의 해시를 남긴다. 훈련과 시험의 피험자 교집합이 없고 각 사람이 한 번씩 시험되는지 확인한다. 사람의 신원을 복원하거나 식별자를 공개하지 않는다.
2. 0번과 Multiverse를 대조한다. 8관절·2좌표와 161시점의 축 순서, 원소 차이, 입력·라벨·사례 대응을 검증한다. 동일한 분할은 원래 예측을 재사용한다. 값의 정밀도나 순서가 다르다면 구별해 기록하고 5회 모두 원저자 자료로 적합한다. 사람별 대응이 검증되지 않으면 사람 단위 분석을 중단하고 불일치 이유를 기록한다.
3. **MRS와 고정식** `wide_radial_C` **및 PatchMTSC**를 비교한다. MRS가 고정식과 같은 경로를 골랐으면 예측을 공유한다. CPU 단일 스레드, PatchMTSC는 위의 구현·기본 인자(시드 0, 100 epoch, 배치 16, 내부 검증 20%)를 사용한다. 내부 검증은 구현이 제공한 사례 단위 분할이다. 시험 피험자는 어느 훈련에도 넣지 않는다. 별도 튜닝이나 시드 선별은 하지 않는다. 한 작업이 9 GiB를 넘거나 전체 메모리 여유가 줄면 멈추고 누락을 표시한다.
4. 주로 볼 값은 **5개 분할 정확도의 산술평균과 분할별 차이**다. 0번과 1~4번을 분리한다. 원 논문의 9개 앙상블도 같은 행에서 참고한다. 보조 지표는 균형 정확도, 사례별 적중 수, 개인별 평균 차이, 한 사람씩 제외한 범위와 20,000회 피험자 재추출 구간(시드 18054)이다. 분할마다 사람 수를 유지한다. 훈련 사례가 분할 사이에 겹치므로 이 구간은 이번 학습 결과에서 시험 대상 구성에 대한 민감도만 나타낸다.

## 훈련 표본을 조금 바꾸면 같은 식을 고를까?

세 자료 모두 원래 시험은 그대로 보존한다. 시드 18001~18020으로 각 훈련 클래스의 10%를 내림해 무작위로 뺀다. 나머지 사례의 원래 순서를 지키고 매번 처음부터 MRS와 고정식을 적합한다. 선택이 같으면 적합과 예측을 재사용한다. 원래 시험에 대한 정답을 다시 붙이기 전에 예측을 고정한다.

선택한 식의 빈도, 원래 성적의 변화, 적중 수·정확도 범위, 원래 비교표 최고보다 높은 횟수 및 동률 횟수를 쓴다. 마지막 지표는 원래 표의 높이를 기준으로 한 감도다. 서로 다른 양의 훈련 자료를 사용하므로 다른 방법을 이겼다는 뜻으로 쓰지 않는다. 20회는 독립 증거로 세지 않는다. 훈련 수가 1,536건 경계를 넘나들면 기저 근사도 달라진다. 입력 구성과 근사의 결합 효과로 해석한다.

**판정 제한** · 1건 차이는 어떤 한 사례의 판정이 뒤집혀도 사라질 수 있다. 모든 조건에서 높은 평균이 관측되더라도 최신의 모든 강한 방법과 같은 규약에서 비교하지 못하면 세계 최고로 부르지 않는다. 후속 모델을 만들거나 시험 결과를 반영해 추천기를 수정하지 않는다.

## 원자료 대응 검사 · 추가 학습 전

[파일과 SHA-256](../../results/12-18/18/rehab_files.csv) · [행별 코드와 별도 명단의 수](../../results/12-18/18/rehab_parts.csv) · [분할별 검사](../../results/12-18/18/rehab_folds.csv) · [전체](../../results/12-18/18/rehab_audit.csv) · [검사 코드](../../src/mrs/rehab_audit18.py)

* 0번은 원래 1,992개 훈련 입력과 440개 시험 입력의 **모든 값과 라벨 순서가 일치**했다. MRS와 고정식은 이전 예측을 재사용한다. 원본의 16채널을 그대로 읽는다. [원 논문의 앙상블 코드](https://github.com/MSD-IRIMAS/DeepRehabPile/blob/f7e4d81502a668bfc2c126105777f328b6259d8c/deep_rehab_pile/utils/_utils.py)는 훈련 범위로 관절별 정규화를 추가한다. 파이프라인 전체의 참고 비교로만 쓴다.
* 별도 피험자 명단에는 54개 번호가 있다. 행과 일대일 대응하는 파일에는 **52개 그룹**이 있다. 두 번호 체계를 같다고 간주할 수 없다. 2,432개 원 입력이 모두 다르고 같은 입력·라벨이 다섯 분할에 모두 존재했다. 입력별로 붙은 그룹은 매번 일치했다. 행에 붙은 코드로 보면 다섯 번 모두 훈련·시험 간 겹침이 없고 52개 그룹이 한 번씩만 시험에 들어갔다.
* 이 조건에서 행 수준 코드로 묶은 52개 그룹의 민감도를 계산할 수 있다. 명단만으로 개별 사람이 실제로 어떻게 대응하는지는 알 수 없다. 54명을 모두 확인했다는 주장이나 개별 신원 추정은 하지 않는다. 시험 행의 결과는 2,432건의 서로 다른 입력을 기준으로 한다.
