"""Generate the single per-dataset accuracy / time / memory page from the scored tables."""
import numpy as np
import pandas as pd
from tasks import ROOT
from score18 import rd
from lock18 import verify
from batch18 import verify as check_batch


def num(x,unit='',signed=False):
    if pd.isna(x):
        return '—'
    if abs(x)<.000001:
        x=0.
    if 0<abs(x)<.005:
        return ('+' if signed and x>0 else '−' if x<0 else '')+'<0.005'+unit
    return (f'{x:+.2f}' if signed and x else f'{x:.2f}').replace('-','−')+unit


def methods(label):
    if pd.isna(label):
        return ''
    z=label.split('|')
    return ' · '+z[0]+(f' 외 {len(z)-1}' if len(z)>1 else '')


def relative(a,b):
    return (a/b-1)*100 if b and np.isfinite(b) else np.nan


def tables(board,q,summary,records):
    groups=[('단변량 8종',board[(board.pool=='sealed')&(board.channels==1)]),
            ('다변량 22종',board[(board.pool=='sealed')&(board.channels>1)]),
            ('보조 2종',board[board.pool=='oracle'])]
    assert [len(x) for _,x in groups]==[8,22,2]
    out=['# 18 · 시계열별 정확도와 실행 비용','',
        '[전체 기록](README.md) · [연구 결과](../research/12-18/18.md) · [판정 기준](../research/12-18/18-plan.md) · [원표](../results/12-18/18)','',
        '**원래 분할에서 추천기가 고른 식 한 개의 성적을 보여 주는 결과다.** 비교용으로 학습한 여덟 식 중 시험에서 잘 나온 식으로 바꾸지 않았다. 주 평가 30종과 앞선 연구에 노출된 보조 2종을 구분한다.','',
        '[14종을 30번씩 반복한 결과](../research/12-18/18-repeat.md) · [조정 동작의 5개 분할](../research/12-18/18-candidates.md) · [고정식에 뒤진 이유](../research/12-18/18-explanation.md)','',
        '## 정확도','',
        '자료명은 원본 배포 페이지로 연결된다. 비교표 최고는 기본 분할에서 별칭·외부 사전학습·이전 연구까지 포함한 [확장표](../results/12-18/18/all_public.csv)의 최대다. 조건이 다른 값도 포함한 참고치다. 세계 기록 판정은 [별도 검토](../research/12-18/18.md)를 따른다. 차이는 %p, 상대 변화는 차이를 상대 정확도로 나눈 백분율이다.','',
        '**추가 문헌 확인** · EigenWorms는 [XEM 논문 표 7](https://arxiv.org/pdf/2005.03645#page=22)의 RFM 100%와 비교하면 **−0.76%p**다. 표에 적힌 +1.53%p는 아래에 사용한 비교표 안에서의 차이다. [자료와 판본 검토](../research/12-18/18-audit.md)','']
    for name,v in groups:
        out+=['### '+name,'','| 자료 | 적중 / 시험 | MRS | 비교표 최고 · 방법 | 차이 | 상대 변화 |',
                             '|---|---:|---:|---|---:|---:|']
        for r in v.itertuples():
            assert r.correct==q.loc[r.dataset,'mrs_correct']
            link='https://zenodo.org/records/'+str(records[r.dataset])
            delta=r.mrs-r.expanded
            if pd.notna(delta):
                assert abs(delta-r.expanded_gap)<1.e-6 and abs(relative(r.mrs,r.expanded)-r.expanded_relative_pct)<1.e-6
            out.append(f'| [{r.dataset}]({link}) | {r.correct:,} / {r.test:,} | {num(r.mrs,"%")} | '
                       f'{num(r.expanded,"%")}{methods(r.expanded_methods)} | {num(delta,"%p",True)} | '
                       f'{num(relative(r.mrs,r.expanded),"%",True)} |')
        out+=['']
    out+=['[최고값 동률·비교 수·별칭 구분](../results/12-18/18/leader_check.csv) · [기본 대조](../results/12-18/18/test_public.csv) · [추가 대조](../results/12-18/18/other_scores.csv) · [배포 버전](../results/12-18/18/version_check.csv)','',
          '## 같은 장비에서 측정한 비용','',
          'CPU 1스레드, 선택·학습·예측 합산, 예열과 자료 읽기 제외. 각 행의 두 시간, 정확도 차이와 메모리 변화는 **직접 실행한 MR-Hydra**와 비교한다. 시간비는 상대 시간 ÷ MRS 시간으로 1보다 크면 MRS가 빠르다. 메모리는 실행 직전 대비 증가한 상주 메모리의 차이로, 양수면 MRS가 덜 썼다.','',
          f'여덟 식을 전부 따로 실행한 합계와 비교하면 30종에서 MRS가 중앙 {summary["median"]:.2f}배 빨랐다. 공유 계산 없는 전수 실행과 비교한 값이다. [과제별 비용과 선택한 식](../results/12-18/18/search_cost.csv)에서 비용과 함께 각 식의 선택 손실을 확인할 수 있다.','',
          '| 주 평가 자료 | MRS 초 | MR-Hydra 초 | 시간비 | 정확도 차이 | 절감 MiB |',
          '|---|---:|---:|---:|---:|---:|']
    for r in board[board.pool=='sealed'].itertuples():
        x=q.loc[r.dataset]
        saving=x.mrh_mb-x.mrs_mb
        ratio=x.mrh_s/x.mrs_s
        a=x.mrs-x.mrh
        out.append(f'| {r.dataset} | {num(x.mrs_s)} | {num(x.mrh_s)} | {num(ratio,"배")} | '
                   f'{num(a,"%p",True)} | {num(saving,"",True)} |')
    out+=['','원본 MR-Hydra가 [메모리 제한](../results/12-18/18/exclusions.csv)에 걸린 경우 해당 값은 비워 두었다. '
           '양쪽 훈련 사례 수를 줄인 결과와 128개씩 변환한 결과는 [보조 검사](../results/12-18/18/memory_pairs.csv), 저장 방식을 바꿔 완주한 경우의 정확도는 [29종 비교](../results/12-18/18/available_scores.csv)에서 확인할 수 있다. '
           '각 시간은 실행별 합계를 낸 뒤 중앙값을 취했다. [반복별 시간과 메모리](../results/12-18/18/commitments.csv) · '
           '[보수적 속도비](../results/12-18/18/timing_checks.csv) · [전체 성적](../results/12-18/18/test_metrics.csv)','']
    return '\n'.join(out)


def main():
    verify()
    check_batch()
    board=rd('leader_check')
    q=rd('test_comparison').set_index('dataset')
    mem=rd('memory_pairs').set_index('dataset')
    sums=rd('search_summary').set_index('scope').loc['all']
    ver=rd('version_check')
    assert len(q)==len(board)==len(mem)==32 and q.index.is_unique and board.dataset.is_unique
    assert (ver.groupby('dataset').local_record.nunique()==1).all()
    version=ver.groupby('dataset').local_record.first().to_dict()
    page=tables(board,q,sums,version)
    assert page.count('https://zenodo.org/records/')==32
    assert '| nan' not in page.lower()
    (ROOT/'records'/'18.md').write_text(page,encoding='utf-8',newline='\n')
    print('Rendered 30+2 accuracy rows and 30 resource rows')


if __name__=='__main__':
    main()
