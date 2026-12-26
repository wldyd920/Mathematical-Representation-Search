# 04단계 · 원문 대조와 재현

[연구 결과](../../research/04-research-knowledge/README.md) · [16개 결과표](../../results/phase04/README.md)

Python 3.12.16과 pdfplumber 0.11.9에서 검증했다. 저장소 루트에서 아래 순서로 실행한다. GPU는 쓰지 않는다. PDF를 내려받으려면 인터넷 연결이 필요하다.

```sh
python -m pip install pdfplumber==0.11.9
python src/phase04/extract.py
python src/phase04/build.py
python src/phase04/audit.py
python src/phase04/contexts.py
```

- [papers.py](papers.py)는 [목록](../../results/phase04/papers.csv)에 고정한 문서의 버전과 SHA-256을 검사한다. PDF는 `tmp/pdfs/mrs04`에 보관한다. 해시가 일치하지 않으면 판독을 중지한다. 원문을 확인한 뒤 버전과 판독 위치를 함께 갱신해야 한다.
- [annotations.py](annotations.py)는 화면에서 검수한 숫자와 위치다. [extract.py](extract.py)는 PDF에서 지정한 부분을 읽고 기대값과 대조한다. Poppler의 pdftoppm으로 원문을 렌더링해 표 머리글, 행, 각주와 방법을 검수했다. 낯선 양식을 자동으로 해석하는 기능은 없다.
- [formulas.py](formulas.py)와 [build.py](build.py)는 수식 표기를 정리하고 두 칸을 짝짓는다. 실험 조건과 등급은 수동 판정이다. [audit.py](audit.py)는 후보의 원문 위치와 조건, 수치 방향, 분할 및 잘못된 연결 차단 여부를 점검한다. [contexts.py](contexts.py)는 예산과 반복 수 공개 여부, 비교 방향의 변화를 집계한다.
- 새 자료를 늘릴 때에는 표의 블록과 의미, 직접 비교로 허용할 대조 규칙, 출처·계보를 함께 추가한다. 조건이 불명확한 비교는 묶음이나 배경으로 보존한다. 새 논문의 성적을 보고 분할을 바꾸지 않는다.

원문 PDF와 임시 이미지는 Git에 포함하지 않는다. 별도 임시 경로에 코드와 버전 목록만 복사하고 PDF를 새로 받은 뒤 결과 CSV 16개가 바이트 단위로 동일함을 확인했다. 이 단계의 모든 점수는 원 논문에서 보고한 값이다.
