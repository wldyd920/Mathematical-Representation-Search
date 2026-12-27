# 18 · 비교 모델의 메모리 제한 확인

[원래 계획](18-plan.md) · [비교 기준](18-review.md) · [17단계의 메모리 측정](17-memory.md)

2026-12-28 KST. 원래 예측 중 MixedShapesRegularTrain과 FaceDetection에서 참조 구현이 9 GiB 작업 한도를 넘었다. 이 문서는 그 관찰 후에 추가한 보조 검사다. **시험 정답과 자료별 공개 점수를 조회하기 전**에 정했다.

### 두 조건

1. 주 평가에는 [aeon 1.3.0의 MR-Hydra](https://www.aeon-toolkit.org/en/v1.3.0/api_reference/auto_generated/aeon.classification.convolution_based.MultiRocketHydraClassifier.html)를 변경 없이 쓴다. 모든 훈련 사례를 쓰는 실행이 중단되면 그 자료를 결측으로 둔다. 훈련 수가 1,536을 넘으면 두 모델 모두 같은 1,536건으로 한 번 평가한다. 이 실행까지 메모리 한도를 넘으면 성공한 단계와 중단 지점만 기록한다.
2. 보조 검사에서는 훈련 사례와 시험 사례를 모두 유지한다. [Hydra 1.3.0](https://github.com/aeon-toolkit/aeon/blob/v1.3.0/aeon/transformations/collection/convolution_based/_hydra.py)의 변환이 전체 입력을 한 번에 처리한다. 내부 구현에 이미 있는 `batch`를 호출해 128건씩 처리한다. [분류기](https://github.com/aeon-toolkit/aeon/blob/v1.3.0/aeon/classification/convolution_based/_mr_hydra.py)의 난수, 필터, 표준화, MultiRocket, 릿지와 분류 기준은 그대로 둔다. 본 연구에 사용한 패키지의 두 파일을 릴리스 원문과 대조했다. [Hydra](https://link.springer.com/article/10.1007/s10618-023-00939-3)와 [MultiRocket](https://link.springer.com/article/10.1007/s10618-022-00844-1)의 속도를 여기서 측정한 시간과 직접 비교하지 않는다.

### 무엇을 확인하나?

* 방식 2를 원래 구현이 메모리로 중단된 모든 자료에 적용한다. 별도로 원래 순서에서 단변량·다변량별 최초 완주 한 건씩을 양성 대조로 삼아 원래 예측과 사례별 일치율을 계산한다. 부동소수점 계산 순서의 영향이 있을 수 있어 수학적 동일성을 전제하지 않는다.
* 새 프로세스에서 시드 0, 1스레드, 9 GiB 작업 한도, 사용 가능 메모리 8 GiB 보호 조건을 유지한다. 한 번 실행하고 중단 지점, 시간, 메모리와 예측 해시를 보관한다. 실패한 자료만 골라 임의 설정을 다시 조정하지 않는다. 원래 분할의 보조 예측도 채점 전에 공개한다.
* 1,536건의 양쪽 짝 비교와 128건씩 변환한 전체 자료 비교를 나눠, 원래 비교에서 빠진 과제가 평균 차이를 바꾸는지 본다. 원래 구현의 주 검정과 속도 판정은 바꾸지 않는다. 메모리 중단은 해당 장비의 제약이며 MRS가 더 정확하다는 증거는 아니다.

### 실행 중 확인한 예외

2026-12-28 KST, 채점 전. TactileTextureRecognition은 원래 구현이 9,263.16 MiB, 1,536개로 제한한 구현도 9,387.47 MiB까지 올라갔다. 보호 장치가 두 실행을 모두 중단했다. 처음에는 축소 실행의 중단으로 다음 과제의 구동까지 멈췄다. 다음 과제부터 동일한 작업자로 재개했다. [복구 코드](../../src/mrs/recover18.py)가 진단 로그에서 중단 사유를 읽고 [검증 코드](../../src/mrs/lock18.py)는 명시적으로 기록된 누락만 허용한다. 성공한 축소 MRS의 예측은 보존하지만 양쪽을 비교할 때 이 행을 제외한다. 분류기와 [최초 실행 코드](https://github.com/wldyd920/Mathematical-Representation-Search/blob/02f8a76/src/mrs/measure18.py)는 변경하지 않았다.
