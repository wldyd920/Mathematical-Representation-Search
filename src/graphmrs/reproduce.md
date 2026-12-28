# MRS 19–25 · 결과 확인과 재실행

[가벼운 실행 방법](README.md) · [연구 개요](../../research/19-25/README.md) · [실측 원표](../../results/19-25) · [정정 이력](../../research/19-25/correction.md)

실험 프로그램은 기존 이름으로 결과를 저장한다. 이미 공개한 실행의 검산과 새 학습은 **서로 다른 복제본과 캐시**에서 하는 편이 안전하다. 새로 측정한 시간은 손실과 보상에도 쓰여 최종 가중치와 선택이 달라질 수 있다.

## 환경

Windows, CPython 3.10.14, Ryzen 7 3700X, RAM 32 GiB, GeForce RTX 2070 8 GiB에서 수행했다. GPU는 21단계 그래프 학습과 22단계 TabICLv2 추론에만 사용했다. 동시 작업과 짧은 대기가 있으므로 벽시계 시간은 다른 환경에서 그대로 재현되지 않는다. 수치나 해시가 다른 실행을 같은 기록으로 간주하지 않는다. 아래는 저장소 최상위에서 사용하는 PowerShell 명령이다.

```powershell
python -m pip install -r src/graphmrs/requirements-research.txt
$env:PYTHONUTF8="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
```

기본 캐시는 시스템 임시 디렉터리의 `mrs-19-25`이며 `MRS_WORK`로 바꿀 수 있다. 개발 자료는 [기존 캐시와 로더](../mrs/reproduce.md#1217단계-개발-실험)를 사용한다. 이전 단계의 시험 점수는 학습 파일로 합치지 않는다. 21단계의 원본 성적 텐서는 약 751 MiB, 25단계 9종의 원본은 약 3.20 GB다. 중간 파일과 과거 자료 공간은 별도로 필요하다.

## 1. 공개 기록 확인

**원시 시계열 없이 재생**할 때는 이 부분만 실행한다. 수치 배열 A, 측정표, 훈련 특징으로 모든 업데이트를 복원한다. 스크립트는 제안·보상에 쓰인 실제 관측을 읽고 각 상태의 파라미터 해시와 1,920개 결정을 비교한다. 윈도우 외 환경에서 BLAS 및 PyTorch 차이로 바이트 일치에 실패할 수 있다.

```powershell
python src/graphmrs/test_graph.py
python src/graphmrs/test_feedback.py
python src/graphmrs/batch_check.py
python src/graphmrs/test_deploy.py
python src/graphmrs/audit.py
python src/graphmrs/trace24.py
python src/graphmrs/run24.py audit
python src/graphmrs/replay24.py
```

`audit.py`는 공개 원표의 추천·실측값을 다시 결합한다. 공개 결과만으로 25단계도 검산하려면 `python src/graphmrs/audit.py --final`을 사용한다. 이미 집계된 정답 수, 클래스별 결과, 부트스트랩 구간과 봉인한 예측이 서로 맞는지 확인한다. 시험 정답 원본을 읽는 재채점은 아래에서 별도로 진행한다.

**기존 외부 예측을 검산**할 때는 원본 파일의 크기와 MD5를 [공개 목록](../mrs/sources.py)으로, 예측 표의 SHA-256을 각 과제의 seal.csv로 확인한다. 정답은 클래스 이름을 소문자화한 뒤 훈련부에서 정렬한 번호로 대조한다. 전체 점수 재계산에는 이전 150종의 투영 배열도 필요하다.

```powershell
python src/graphmrs/archive20.py
python src/graphmrs/verify25.py
python src/graphmrs/refit25.py
```

`refit25.py`는 선택 재현용이다. 9종의 원본 입력을 다시 읽고 배포용 API로 기본 추천을 적합한다. 시험 정답은 읽지 않고 예측을 113건씩 처리해 원래의 128건씩 처리한 결과와 전수 대조한다. 채점만 검산할 때는 이 추가 적합을 생략할 수 있다.

대용량 다운로드가 끊길 경우 `python src/graphmrs/resume20.py`는 16 MiB 부분 전송을 이어 간다. 완료 후 `archive20.py`를 한 번 더 실행해 전체 출처와 해시 목록을 만든다. 원자료는 저장소에 포함하지 않는다. 각 발행처의 자료 이용 조건을 확인한다.

## 2. 공개 자료에서 새로 학습

### 19–21 · 그래프 만들기와 구조 검증

개발 자료를 처음 복원하려면 [기존 준비 절차](../mrs/reproduce.md#1217단계-개발-실험)에 따라 이전 데이터만 준비한다. 그래프 실험만 할 때는 첫 두 줄을 제외할 수 있다.

```powershell
python src/graphmrs/split20.py
python src/graphmrs/literature20.py
python src/graphmrs/cells20.py
python src/graphmrs/test_graph.py
python src/graphmrs/fit21.py
python src/graphmrs/assess21.py
python src/graphmrs/check21.py
python src/graphmrs/space21.py
python src/graphmrs/audit.py --cells
```

셀 학습은 5겹 × 8가지 방법 × 난수 2개다. 유효 경로군을 분할 단위로 삼는다. 세 과제의 성능값은 [고정된 Syne Tune 버전](cells20.py)에서 복원한다. 이미 학습된 가중치로 이웃을 평가할 때는 학습부에서만 검색한다.

### 22–23 · 성능 예측과 후보 생성

```powershell
python src/graphmrs/programs.py
python src/graphmrs/train22.py
python src/graphmrs/train22.py --summary
python src/graphmrs/assess22.py dag blind regression set paper cell_init boost extra fixed
python src/graphmrs/assess22.py tabicl
python src/graphmrs/assess22.py assess
python src/graphmrs/transfer21.py dag
python src/graphmrs/transfer21.py regression
python src/graphmrs/transfer21.py report
python src/graphmrs/seed21.py pretrain
python src/graphmrs/seed21.py finetune
python src/graphmrs/seed21.py report
python src/graphmrs/generate23.py propose
python src/graphmrs/generate23.py evaluate
```

TabICLv2는 [해시가 고정된 공개 회귀 가중치](assess22.py)를 내려받는다. 21단계 초기화 대조군 이외의 22단계 주 예측기와 23·24단계는 셀 가중치에 의존하지 않는다. 추천 로그를 실제 결과와 결합하기 전에 [23단계처럼](https://github.com/wldyd920/Mathematical-Representation-Search/commit/1135548) 저장한다.

### 24 · 분류기 결과로 설계기를 갱신하기

```powershell
python src/graphmrs/run24.py generate
python src/graphmrs/export24.py
python src/graphmrs/assess24.py fit
python src/graphmrs/replay24.py
python src/graphmrs/grid24.py --worker 0 --workers 1
python src/graphmrs/cross24.py
python src/graphmrs/gaps24.py
python src/graphmrs/neighbors24.py
python src/graphmrs/match24.py
python src/graphmrs/series21.py
python src/graphmrs/timing24.py run report
```

[주 실험의 고정 시점](https://github.com/wldyd920/Mathematical-Representation-Search/commit/bb6fd43)은 generate와 export 다음, 전이 적합 전이다. export24는 첫 번째 순서의 A·D 가중치와 mrs25의 파일 해시를 새 기록으로 교체한다. 기존 공개 기록 재생에는 export를 실행하지 않는다. grid24부터는 별도의 탐색 분석이며 20×1,024개 적합을 수행한다. 구간별로 작업할 때는 train22와 grid24 각각에서 `--workers 2`와 `--worker 0`, `--worker 1`을 나눠 지정한다.

### 25 · 공개 분할에 대한 독립 평가

```powershell
python src/graphmrs/archive20.py
python src/graphmrs/references25.py index
python src/graphmrs/outer25.py design
python src/graphmrs/outer25.py seal
python src/graphmrs/scale25.py
python src/graphmrs/diagnose25.py
python src/graphmrs/support25.py
python src/graphmrs/verify25.py
```

design은 TRAIN만 사용하고 seal은 TEST의 각 행에서 정답 필드를 분리해 버린다. 이미 한 번 채점한 자료를 다시 시험할 때는 독립 평가로 세지 않는다. scale25는 호주 강우 자료의 고정된 추가 비교용이며 원래 선택된 구조를 확인한다. 새 실행에서 다른 구조를 골랐다면 원래의 민감도 분석과 구분해야 한다.

아래 명령은 9종의 결정·예측과 검산표를 모두 고정한 뒤 수행한다. 첫 명령은 원본 시험 정답을 읽어 채점하고 두 번째로 별도 구현에서 검산한다. 세 번째는 [Multiverse 결과](https://github.com/aeon-toolkit/multiverse/tree/adc21c11e42c32ab981f7edb2b0d45e1a38f812a/results/multiverse)의 기본 분할과 대조한다.

```powershell
python src/graphmrs/score25.py
python src/graphmrs/rescore25.py
python src/graphmrs/references25.py compare
python src/graphmrs/sensitivity25.py
python src/graphmrs/monster25.py fetch
python src/graphmrs/monster25.py compare
python src/graphmrs/forecasters25.py
python src/graphmrs/refit25.py
```

`match24.py`와 `series21.py`에는 `replay24.py`로 복원한 가중치와 공개된 전수 실측표가 필요하다. `monster25.py`는 보조 외부 비교다. Hugging Face에서 추가로 입력 약 1.08 GB와 분할 파일을 읽는다. `compare`는 시험 정답과 타 논문의 공개 예측 파일을 사용하므로 모든 추천을 고정하고 채점한 뒤 실행한다.

### 25 · 시험 후에 추가한 탐색 분석과 전체 검산

```powershell
python src/graphmrs/windows25.py
python src/graphmrs/crowd25.py verify
python src/graphmrs/crowd25.py loo
python src/graphmrs/crowd25.py summary
python src/graphmrs/groups25.py panel
python src/graphmrs/groups25.py people
python src/graphmrs/checkpeople25.py
python src/graphmrs/audit.py --cells --final --save
```

1. `windows25.py`는 원문에서 훈련·검증 구간과 공식 분할 간 부분 일치를 센다. `crowd25.py verify`는 MONSTER 0번 분할에서 이미 결정했던 뇌파 네 모델의 최종 예측을 대조한다.
2. `loo`는 원래 TRAIN의 10명에 대해서만 한 명씩 제외한다. 매회 나머지 9명에서 후보 선택과 적합을 수행한다. 모든 참가자를 실행한 다음에 `summary`로 통합한다. 한 명씩 재현할 때는 `loo 0`부터 `loo 9`까지 지정할 수 있다. 시간 측정값은 실행마다 달라질 수 있다.
3. `groups25.py panel`은 그룹 분리가 가능한 5종의 훈련부에서 다시 내부 검증한다. `people`은 바로 앞 `loo`에서 만든 훈련부 전용 예측 파일과 지문을 확인한다. 원래 참가자 제외 순서를 유지하며 안쪽에 있는 9명도 나눠 선택과 투표를 다시 계산한다. `checkpeople25.py`는 훈련부에만 있는 예측을 읽어 이진 투표를 다시 계산하고 200개 조건의 혼동행렬과 점수를 대조한다. 기존 외부 시험 성적을 재선택하지 않는다.
4. 새로 적합할 때는 **새 MRS_WORK 경로**로 원자료 준비부터 실행한다. `crowd25`의 프로그램별 결과는 중단 후 이어갈 수 있도록 캐시한다. 같은 실험의 `loo`, `summary`, `people` 사이에 캐시를 교체하면 안 된다.
5. 공개표만 검산하는 `audit.py --final`은 배포 예측, 원천 단위 통계, 참가자별 점수 합계, 그룹별 후보 순위와 투표 가중치도 검사한다. `--cells`를 더하면 원래의 이미지 성적 배열이 필요하고 `--save`는 [검산표](../../results/19-25/audit.csv)를 새로 기록한다. 모든 재학습은 별도 복제본에서 수행하고 기존의 고정 파일과 독립적으로 비교한다.

사전학습, 원천 내 검증, 다른 원천에 대한 내부 평가와 외부 시험을 섞지 않는다. 모든 공개 성적을 재현한 것이 아니며 동일 자료의 공식 분할과 표에 남은 수치를 비교한다.
