# MRS 12–18 재현 안내

[내 데이터에 적용](README.md) · [단계별 결과](../../research/12-18/README.md) · [측정 파일](../../results/12-18) · [평가 계획](../../research/12-18/18-plan.md)

이미 배포된 모델은 [작은 의존성 목록](requirements.txt)만 필요하다. 이 페이지는 공개 실험 기록을 검산하거나 전체 실험을 반복할 때 사용한다. 연구용 명령은 저장소 최상위에서 실행한다. **재실행은 별도 복제본과 빈 캐시를 권장한다.** 실험 스크립트가 같은 이름의 결과를 쓰고, 부분 완료한 실행은 캐시에서 재개하기 때문이다.

## 환경

Windows 11, Ryzen 7 3700X, 메모리 32 GiB, CPython 3.10.14를 썼다. GPU는 사용하지 않았다. [연구 의존성](requirements-research.txt)은 이 실행의 수치 계산과 비교 모델 버전을 담았다. PyTorch는 CPU용을 사용할 수 있다. 저장소와 실험 환경은 SciPy 1.13.0이다. 모델이 내보낸 추론 폴더의 `requirements.txt`에만 1.13.1이 적혀 있다. 예제에서는 두 버전의 분류 결과가 같았다. 다른 자료와 운영체제에서는 수치 오차와 실행 시간의 차이가 생길 수 있다.

```powershell
python -m pip install -r src/mrs/requirements-research.txt
$env:OMP_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
$env:PYTHONUTF8="1"
python src/mrs/test_mrs.py
python src/mrs/test18.py
python src/mrs/test18_checks.py
python src/mrs/test18_reports.py
python src/mrs/splits18.py test
python src/mrs/stability18.py test
python src/mrs/test18_candidates.py
python src/mrs/audit_candidates18.py test
python src/mrs/explain18.py test
```

위 검사는 모의 입력을 사용한다. 기본 원자료 캐시는 시스템 임시 디렉터리의 `mrs-12-18`이다. `MRS_DATA`로 바꿀 수 있다. 구형 자료 로더는 별도의 임시 폴더를 쓴다. 파일 해시는 바이트 단위이고, 18단계 커밋한 코드와 표는 LF를 사용한다. 시험 라벨의 순서는 TRAIN의 소문자 문자열을 오름차순으로 정렬한 0부터의 번호다.

## 공개 표의 숫자만 빠르게 확인

`python src/mrs/check_roadmap.py`로 [12–18 요약표](../../research/12-18/README.md)의 주요 값 18개를 확인한다. 별도 원자료 다운로드가 없는 집계 검사다. 13단계는 수식별 오차를, 17단계는 추천한 식과 개별 식의 적중 수를 연결하고 나머지는 주로 기록된 적중 수를 사용한다. 원본 정답을 사용한 재채점은 아래와 구분한다.

## 18단계만 다시 확인

기존 개발 실험을 반복할 필요가 없다. [대상 목록](cohorts.json) 중 sealed 30종이 주 평가이고 oracle 2종은 보조다. [다운로드 코드](sources.py)가 공개 Zenodo 파일 64개의 크기·해시를 검사한다. 원자료는 약 5.6 GB이며 배포 저장소에 포함되지 않는다. 자료별 사용 조건은 출처에서 확인한다.

### 공개된 예측부터 검산

```powershell
python src/mrs/lock18.py verify
python src/mrs/batch18.py verify
python src/mrs/check_storage18.py
python src/mrs/check_blocks18.py
python src/mrs/sources.py sealed oracle
python src/mrs/check18.py
python src/mrs/audit_forecasts18.py
```

처음 네 명령은 입력 데이터를 다시 받지 않고 해시와 사례 순서를 검사한다. [독립 검산 코드](check18.py)는 파일과 원본 정답부터 다시 센다. [예측 검산](audit_forecasts18.py)은 7가지 예상 성적의 오차 분해와 두 식씩의 순위 일치를 하나씩 계산한다. 분류기를 호출하지 않는다. 운영체제나 라이브러리의 차이로 새로 학습한 경우와, 이미 발표된 예측을 재채점한 경우는 구분한다.

### 원래 분할에서 다시 훈련

```powershell
python src/mrs/sources.py sealed oracle
python src/mrs/versions18.py
python src/mrs/folds18.py
python src/mrs/measure18.py system
python src/mrs/recover18.py
python src/mrs/batch18.py
python src/mrs/storage18.py test
python src/mrs/storage18.py
python src/mrs/block18.py test
python src/mrs/block18.py
python src/mrs/lock18.py
python src/mrs/lock18.py verify
python src/mrs/batch18.py verify
python src/mrs/check_storage18.py
python src/mrs/check_blocks18.py
```

* [측정 코드](measure18.py)는 자료별 새 프로세스를 띄운다. `recover18.py`는 원래 `measure18.py reference`를 자료별로 호출하고 축소 실행까지 중단되면 사유를 기록한 뒤 다음 자료로 넘어간다. `measure18.py system`과 `recover18.py`를 서로 다른 터미널에서 동시 실행해도 된다. 실제 측정은 동시 CPU 작업을 최대 두 개로 제한했다. 적합 전 작은 예제로 예열한다. 같은 시드 0의 반복 3회는 시간 변동을 측정한다. 고정된 식은 한 번씩 실행한다.
* MR-Hydra와 추천기의 입력 행 및 순서는 같다. 9 GiB 작업 한도와 시스템 8 GiB 여유 공간을 보호한다. 중단된 자료는 [메모리 대조 규칙](../../research/12-18/18-memory-plan.md)을 적용한다. 장비에 따라 완주한 과제가 달라질 수 있다. [회귀 행렬 복사만 줄인 검산](../../research/12-18/18-storage-plan.md)은 scikit-learn 1.4.1.post1의 고정 소스를 확인하고 전체 자료를 다시 실행한다. [큰 입력의 행·열 분할](../../research/12-18/18-blocks-plan.md)은 훈련 1,536건 초과 전체에 적용한다. 보조 검산의 성적은 주 검정에서 누락된 점수를 채워 넣지 않는다.
* [원래 계획](../../research/12-18/18-plan.md)에서 시험 정답을 이용하기 전에 예측을 고정했다. 독립적인 재실험도 여기에서 파일 묶음과 커밋을 별도로 남겨야 결과를 보고 모델을 선택한 경우와 구별할 수 있다. 공개 평가에서 이미 본 시험 자료를 다시 실행한 것은 새 독립 검증으로 세지 않는다.

### 채점과 공개 결과 대조

```powershell
python src/mrs/score18.py
python src/mrs/performance18.py
python src/mrs/extra_scores.py 18
python src/mrs/supplement18.py
python src/mrs/survey18.py
python src/mrs/papers18.py
python src/mrs/versions18.py values
python src/mrs/support18.py
python src/mrs/check_storage18.py score
python src/mrs/check_blocks18.py score
python src/mrs/duplicate18.py
python src/mrs/pems18.py
python src/mrs/check18.py
python src/mrs/records18.py
python src/mrs/explain18.py
python src/mrs/specificity18.py
python src/mrs/ceiling18.py
python src/mrs/audit_forecasts18.py
```

기본 비교표는 [방법별 URL과 해시](../../results/12-18/references.csv)를 사용한다. 보완 자료는 저자 저장소에서 고정한 버전을 읽는다. 시험 건수로 만들 수 없는 점수와 자료 판본이 다른 값은 분리한다. 누락된 비교 모델을 0점으로 기록하지 않는다. [검산 기준](../../research/12-18/18-checks.md)을 참조한다. [입력 중복 감사](../../research/12-18/18-duplicates-plan.md)는 원자료 전체를 다시 읽고 PEMS-SF를 UCI 원본과 비교한다.

주 결과 그림은 선택 사항이다. Matplotlib 3.8.4와 맑은 고딕 또는 Noto Sans CJK KR 등 한글 글꼴이 있을 때 `python src/mrs/figure18.py`로 재생성한다. [판정 규약](../../research/12-18/18-plan.md)과 [관측 후 분석](../../research/12-18/18-explanation-plan.md)을 구분한다.

### 같은 자료를 다시 나누는 경우

원래 분할의 평가가 끝난 뒤에만 수행한다. [미리 정한 범위](../../research/12-18/18-repeat-plan.md)에 맞춰 0번은 원래 예측을 재사용한다. 나머지는 매번 처음부터 학습한다. 아래 0과 1은 짝수·홀수 재분할을 맡는 실행 번호다. 동시에 실행할 수 있다.

```powershell
python src/mrs/splits18.py
python src/mrs/repeat18.py 0
python src/mrs/repeat18.py 1
python src/mrs/repeat18.py freeze
# repeat_predictions.csv와 repeat_sha256.csv를 보존한 뒤 채점
python src/mrs/repeat_scores18.py
python src/mrs/audit_repeat18.py
```

[별도 검산](audit_repeat18.py)은 원래 파일과 240개 훈련 목록을 읽어 420개 주 비교를 확인한다. aeon 함수로 훈련·시험을 복원하고 TIGER의 시험 순서는 정렬한 여집합으로 맞춘다. 자료에 있던 모든 채널과 모든 시점이 같은 입력을 뺀 결과도 따로 낸다. 공개 점수만 있는 상대의 중복 제외 정확도는 계산할 수 없다.

### 기존 기록을 더 확인한 경우

[추가 검증 계획](../../research/12-18/18-candidates-plan.md)에서 정한 3종만 사용한다. 원래 분할의 원자료와 채점 표를 먼저 준비한다. 각 `freeze`에서 예측 CSV와 SHA-256 목록을 보존한 뒤 해당 결과를 채점한다. 이미 발표한 예측만 확인한다면 각 `audit_candidates18.py`를 실행하면 된다. 조정 동작 분류 검산에는 `rehab_files18.py`가 받는 원본 파일도 필요하다.

```powershell
python src/mrs/rehab_files18.py
python src/mrs/rehab_audit18.py
python src/mrs/rehab_fit18.py test
python src/mrs/rehab_fit18.py 0
python src/mrs/rehab_fit18.py 1
python src/mrs/rehab_fit18.py freeze
python src/mrs/candidates_scores18.py rehab
python src/mrs/audit_candidates18.py rehab

python src/mrs/stability18.py 0
python src/mrs/stability18.py 1
python src/mrs/stability18.py freeze
python src/mrs/candidates_scores18.py stability
python src/mrs/audit_candidates18.py stability
```

* `rehab_files18.py`는 [원본과 코드 45개](../../results/12-18/18/rehab_files.csv)를 확인한다. `rehab_fit18.py`는 이 중 해시를 지정한 두 Python 파일에서 PatchMTSC를 불러온다. CPU의 단일 시드 실행이므로 다른 환경에서 완전히 같은 체크포인트가 선택된다고 보장할 수 없다.
* 0번의 MRS와 고정식은 원본 훈련·시험의 입력과 정답 순서가 모두 일치할 때만 재사용한다. 행별 그룹 코드는 원자료에서 읽어 계산하며 집계만 공개한다.
* `stability18.py`는 시드를 짝수와 홀수로 나눠 각 훈련 클래스에서 10%를 내림한 만큼 뺀다. 원래 시험 사례들은 매번 같아서 20회 결과가 새로운 시험 20개를 뜻하지 않는다.

## 12–17단계 개발 실험

전체 이력이 있는 별도 복제본에서 실행한다. [11I–11L 환경과 원자료](../prior/README.md)의 기존 결과 파일은 저장소에 들어 있다. 개발 원자료를 새로 받을 때는 다음 순서다. 과거 프로젝트 로더는 TRAIN과 TEST가 한 쌍인 경우 양쪽 모두 내려받는다. 개발용 분할은 TRAIN에서 만든다.

```powershell
python src/cycle2/uea.py
python src/cycle2/holdout.py
python src/series/dataio.py g h u transfer
python src/prior/archive_files.py
python src/prior/inputs.py
python src/prior/inputs.py extra
python src/mrs/sources.py reserve extra probe paper
python src/mrs/tasks.py
```

이전 과제와 새 시험의 입력 중복 검사에는 위의 개발 자료와 18단계 원본을 모두 준비하고 `python src/mrs/exposure18.py`를 실행한다. 과거 시험 파일과 대조하는 `python src/mrs/historical18.py`에는 위의 `src/series/dataio.py`와 `src/cycle2/holdout.py` 외에 `python src/phase03/sources.py`와 `python src/phase11/fetch.py`의 과거 캐시가 필요하다. [입력 목록과 해시 경로](historical18.py)를 확인한다. 이 검사들은 새 모델을 훈련하지 않는다.

아래는 `python src/mrs/파일명.py`에 넣을 실행 순서다. 괄호 속 인수는 파일명 뒤 공백을 두고 붙인다. 각 행은 앞 단계가 만든 수치 캐시와 공개 표를 참조한다.

| 단계 | 실행할 파일 이름과 인수 |
|---|---|
| 12 · 기존 추천기 교정 | `correction`, `correction_interactions`, `correct_development`, `papers`, `paper_audit` |
| 12 · 150종 개발 | `effects`, `context`, `diagnose` (objectives size), `shrinkage`, `check12` |
| 12 · 첫 평가 | `probe12`에서 예측을 저장한 뒤 `score12`, `extra_scores` (12), `audit_probe`, `source_check` (internal test) |
| 13 · 미지의 수식 | `pilots`, `unknown`, `landmark`, `check13` |
| 14 · 표현 생성 | `expressions`, `generate`, `check14` |
| 15 · 구조 생성 | `check_signals`, `design15`, `check15`, `decompose15`, `paired15` |
| 16 · 학습 규칙 | `check_rules`, `learn16`, `converge16`, `isolate16`, `check16` |
| 17 · 통합과 검사 | `pilot17`, `scale_tasks`, `reference17`, `expand17`, `attribute17`, `shape17`, `memory17`, `predict17`, `select17`, `verify17`, `runtime17`, `large17` |

* 출처 분류를 교정한 영향은 [변경 이력](../../research/12-18/provenance.md)에서 확인한다. `source_check`는 과거 커밋 `a3d1753`에 들어 있는 표를 읽는다.
* `predict17.py`는 실측 시간까지 다시 학습해 [추정기 파일](estimates.json)을 갱신한다. 공개된 18단계 예측을 대조할 때는 원래 공개본과 다른 폴더에서 이 작업을 한다. 18단계 채점이나 반복 결과를 개발에 다시 넣지 않는다.
* 결과 해석은 [논문에서 만든 입력의 범위](../../research/12-18/17-forecast.md), [실험 단위](../../research/12-18/17-scale.md), [검증한 모델](../../research/12-18/17.md)을 함께 본다. 초기 실험의 시간과 새 프로세스에서 측정한 18단계 시간을 직접 나누지 않는다.
