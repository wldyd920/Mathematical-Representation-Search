# 04단계 · 논문 비교 자료

[연구 요약](../../research/04-research-knowledge/README.md) · [검증 방법](../../research/04-research-knowledge/audit.md) · [코드](../../src/phase04/README.md)

### 한 쌍의 근거를 추적하는 방법

1. [비교 138쌍](pairs.csv)에서 `baseline_cell`과 `changed_cell`을 고른다. [원문 셀](cells.csv)의 `cell`과 연결하면 PDF 페이지, 표, 행, 열, 링크를 찾을 수 있다. `paper`는 [논문 버전](papers.csv)으로 연결된다. `pdf_line0`은 지정한 버전의 pdfplumber 추출 순서이며 0부터 센다.
2. `before`와 `after`를 [수식 목록](formulas.csv)의 `formula`에 연결한다. `formula_ref`와 `context_ref`는 해당 논문의 수식과 설정 위치다. 식은 사람이 정리한 표기이며 아키텍처 항목은 연산 개요다. `@`는 행렬곱, `*`는 원소별 곱, `Phi`는 표준 정규분포 누적함수다.
3. `benefit`은 클수록 좋은 지표에서 변경값−기준값, 작을수록 좋은 지표에서 기준값−변경값이다. 양수면 개선이다. `_pct` 지표 차이는 %p다. MSE와 로그 퍼플렉시티는 보고 단위를 유지했다. `spread`는 해당 표의 부가 수치이며 `uncertainty_type`이 다르면 같은 오차 막대로 사용할 수 없다. 빈칸은 미확인 또는 비해당이고 원문의 대시는 미수렴이다.

### 예측기용으로 분리한 파일

| 파일 | 용도 |
|---|---|
| [inputs.csv](inputs.csv) | 직접 후보의 과제·모델·예정된 설정·전후 수식. `id`는 연결한 다음 입력에서 제거한다. |
| [targets.csv](targets.csv) | 기준 점수·변경 점수·방향을 맞춘 차이·부호. 훈련 전 예측 시 기준 점수도 입력에서 제외한다. |
| [groups.csv](groups.csv) | 출처·데이터·개입 계열. 분할 담당자용이다. |
| [blocks.csv](blocks.csv) | `constraint`마다 같은 `block`을 통째로 묶는다. 최종 훈련·평가 분할은 정하지 않았다. |

`pairs.csv`와 `cells.csv`에는 정답이 들어 있다. 제목·논문 ID·행 번호·검수 사유·정답을 모델에 제공하지 않는다. 식과 데이터 조합 자체로 출처가 드러날 가능성은 남아 있다.

### 진단 결과

[논문별 분류](counts.csv) · [엄격한 조건별 수량](quality.csv) · [원천별 분포](support.csv) · [중복과 버전 충돌](duplicates.csv) · [설정별 방향 비교](context_changes.csv) · [평가 집단 수](coverage.csv) · [잘못된 분할 대조](overlap_control.csv) · [오류 차단 시험](rejection_tests.csv)

`context_changes.csv`는 같은 논문에서 수식 변경의 효과를 다시 대조한다. `first`와 `second`는 각각 `pairs.csv`의 `id`다. 한 비교가 여러 대조에 반복 등장한다. `reported_tie`는 보고된 숫자가 같다는 뜻이며 통계적 동등성 검정 결과가 아니다.
