# 18단계 평가 자료 읽기

[결론](../../../research/12-18/18.md) · [연구 목차](../../../research/12-18/README.md) · [판정 기준](../../../research/12-18/18-plan.md) · [재현 명령](../../../src/mrs/reproduce.md) · [사용법](../../../src/mrs/README.md)

## 채점 전 공개한 기록

* [원래 분할의 예측과 측정](https://github.com/wldyd920/Mathematical-Representation-Search/tree/271a340/results/12-18/18) · 주 평가 30종과 보조 2종, 시험 48,438건. [예측표](predictions.csv)와 [실행표](commitments.csv)는 서로 다른 단위다.
* [128건씩 처리한 비교 모델](https://github.com/wldyd920/Mathematical-Representation-Search/tree/a609cf4/results/12-18/18) · 원본과 대조한 2종 및 메모리 한도에 걸린 9종. [처리 기록](batch_log.csv) · [예측](batch_predictions.csv)
* [회귀 배열을 덜 복사한 검산](https://github.com/wldyd920/Mathematical-Representation-Search/tree/1339916/results/12-18/18) · 32종에 적용해 31종을 완료했다. [처리 기록](storage_log.csv) · [예측](storage_predictions.csv)
* [큰 행렬을 나눈 검산](https://github.com/wldyd920/Mathematical-Representation-Search/tree/8a98733/results/12-18/18) · 12종 중 11종 완료. [원기록](block_log.csv) · [사례별 예측](block_predictions.csv)
* [반복 420분할](https://github.com/wldyd920/Mathematical-Representation-Search/tree/80f6581/results/12-18/18) · 원래 14개와 새로 학습한 406개. [예측](repeat_predictions.csv) · [체크섬](repeat_sha256.csv)
* [조정 동작 5개 분할](https://github.com/wldyd920/Mathematical-Representation-Search/tree/885469a/results/12-18/18) · 원 연구의 2,432건을 한 번씩 시험했다. [예측](rehab_predictions.csv) · [체크섬](rehab_sha256.csv)
* [훈련 사례를 일부 뺀 60회](https://github.com/wldyd920/Mathematical-Representation-Search/tree/d75cd98/results/12-18/18) · 같은 시험의 반복을 포함해 25,040건. [예측](stability_predictions.csv) · [체크섬](stability_sha256.csv)

## 채점 후 읽을 표

| 질문 | 파일 |
|---|---|
| 훈련 표본을 줄이면 어떻게 되나? | [20회씩 3종](stability_scores.csv) · [고정식과 대조](stability_summary.csv) |
| 조정 동작 분류 결과가 유지됐나? | [입력과 그룹 검사](rehab_audit.csv) · [5개 분할](rehab_scores.csv) · [12개 방법의 성적](rehab_comparisons.csv) · [집계](rehab_summary.csv) · [그룹별 차이](rehab_groups.csv) |
| 원자료 중복에 민감한가? | [420분할의 원래 입력](repeat_identity.csv) · [반복 평균 변화](repeat_clean.csv) · [과거 시험 자료와 겹치는 경우](history_pairs.csv) · [영향](history_summary.csv) |
| 30회 평균이 달라졌나? | [반복 관측](repeats.csv) · [자료별 평균](repeat_means.csv) · [출처별 차이](repeat_summary.csv) · [분할 일치 여부](split_summary.csv) |
| 예상 순위가 왜 틀렸나? | [선택에 따른 점수 차이](decision_effects.csv) · [회귀식 상한](ceilings.csv) · [구성 항](expectation_terms.csv) · [순위 배정 검사](alignment.csv) |
| 이전 자료와 겹쳤나? | [개발 자료와의 대조](exposures.csv) · [비교한 각 조합](exposure_pairs.csv) · [원래 훈련과 시험](identity.csv) |
| 어느 식을 골랐나? | [과제별 주 결과](test_comparison.csv) · [모든 방법](test_metrics.csv) · [집계](summary.csv) · [대응 차이와 구간](contrasts.csv) |
| 어떤 정보를 더해야 유용한가? | [예상과 실제](forecast.csv) · [예측 오차](forecast_summary.csv) · [비교 구간](forecast_contrasts.csv) · [시간 오차](forecast_timing.csv) |
| 빨라졌나? | [비용](cost.csv) · [여덟 식 실행 대비](search_cost.csv) · [실행 순서](order_checks.csv) · [시간비 범위](timing_checks.csv) |
| 어떤 경우에 달라지나? | [입력 크기 등](sensitivity.csv) · [수식 요소](fixed_effects.csv) · [중복](identity.csv) · [중복 제외 결과](identity_summary.csv) |
| 메모리 제한의 영향은? | [축소 또는 배치](memory_pairs.csv) · [저장 방식](storage_agreement.csv) · [행렬 분할](block_agreement.csv) · [전체 훈련 기준 29종](available_summary.csv) |
| 공개표의 최댓값은? | [기본 성적](test_public.csv) · [참고값 포함](all_public.csv) · [자료별 최대](leader_check.csv) · [반복 분할 차이](split_summary.csv) |

[추가 논문 대조](../../../research/12-18/18-audit.md) · [표 출처](survey_files.csv) · [원표 해시](survey_sha256.csv) · [이름 대조](paper_matches.csv) · [후보 수치](paper_screen.csv) · [원문에서 확인한 값](literature_check.csv) · [UCI와 행별 대조](pems_identity.csv) · [판본별 크기](version_comparison.csv)

[왜 추천이 뒤졌나?](../../../research/12-18/18-explanation.md) · [선택과 효과](decision_effects.csv) · [오차의 두 성분](error_parts.csv) · [자료별 순위](alignment_tasks.csv) · [임의 배정과 비교](alignment.csv) · [개발과 평가](alignment_effects.csv)

### 채점 전 어떤 파일을 고정했나?

| 파일 | 읽는 법 |
|---|---|
| [inputs](inputs.csv) | 훈련·시험 수와 채널·길이, 실제 입력 크기, 중복 수, 입력 해시. sealed가 본 평가이고 oracle은 이전 연구에 노출된 보조 자료다. |
| [predictions](predictions.csv) | 원래 TEST 순서의 0부터 시작하는 행 번호와 분류 결과. 정답은 포함하지 않는다. 각 원본 TRAIN 라벨을 소문자 문자열로 정렬한 뒤 0부터 번호를 붙였다. overlap은 훈련 자료에 같은 변환 입력이 있는 시험 사례다. |
| [commitments](commitments.csv) | 한 행이 한 번의 학습과 예측이다. 선택한 식, 비중, 규제값, 훈련 및 추론 시간(초), 메모리(MiB), 반복 순서와 예측 해시를 보관한다. 448회 자체 실행, 69회 원래 MR-Hydra, 13회 축소 실행을 합친 530행이다. |
| [estimates](estimates.csv) | 32종 × 8식의 예상 성적(%)과 예상 학습 시간(초). 어느 열에도 시험 성적을 입력하지 않았다. |
| [initialization](initialization.csv) · [exclusions](exclusions.csv) | 데이터 읽기와 예열, 작업 단위별 중단 사유. 참조 구현의 중단은 비교할 성적이 없다는 뜻이다. |
| [sha256](sha256.csv) · [code](code.csv) | 예측 파일과 코드의 SHA-256. 배열 해시는 형태, 데이터 형식과 연속 바이트를 함께 사용한다. |

`mrs`는 **학습한 추천기**, `direct`는 **같은 축소 시험의 적중률 1위**, `mrh`는 **aeon의 MultiRocket-Hydra**다. 나머지 8열은 [고정한 식의 설명](../../../src/mrs/README.md)을 참고한다. `_limited`는 훈련 표본 자체를 줄인 별도 실행이다. 훈련 정답을 전부 사용하고 기저만 줄이는 주 모델의 근사와 구분한다.

[주 평가 60개 파일의 원자료 목록](../sealed_files.csv) · [보조 4개](../oracle_files.csv) · [배포 판본](version_check.csv) · [비교 결과 출처](../references.csv) · [반복 훈련 행의 출처](fold_files.csv)
