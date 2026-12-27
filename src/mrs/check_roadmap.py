"""Recompute the main 12-18 roadmap entries from the repository (no data download).

A check of aggregation, not independent training. Stage 13 checks reported errors,
17 joins each selection to the actual number of hits in the chosen model, and
12/14/15/16/18 start from counts. A source is not an independent training seed.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'results/12-18'


def table(file):
    return pd.read_csv(ROOT/(file+'.csv'))


def equal(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-6,rtol=0)


def check(stage,z,field,comparison):
    q=z.copy()
    if stage==13:
        q['measure']=q.mae
    else:
        assert ((q.correct>=0)&(q.correct<=q.n)).all()
        q['measure']=100*q.correct/q.n
    for m,entry in comparison.items():
        name,value=entry
        part=q.loc[q[field]==m]
        assert len(part) and part.measure.notna().all()
        n=part.dataset.nunique()
        g=part.group.nunique()
        if stage in [13,14,15,16,17]:
            assert (n,g)==(150,88)
        if stage in [12,18]:
            assert n==(22 if m in ['mrh','mrs_on_mrh'] else 30)
        if stage==12:
            assert g==14
            v=part.measure.mean()
        else:
            v=part.groupby('group').measure.mean().mean()
        equal(v,value)
        print(f'{stage} {name:20} {n:3} tasks {g:2} sources {v:9.5f}')


def main():
    a=table('12/test_metrics').query('pool=="probe"')
    b=table('12/test_summary').set_index('method')
    check(12,a,'method',{m:(m,b.at[m,'mean']) for m in ['mrs12','fixed']})
    a=table('13/tasks').query('section=="single"')
    b=table('13/means').query('section=="single"').set_index('model')
    check(13,a,'model',{m:(m+' MAE',b.at[m,'mae']) for m in ['joint','pilot']})
    a=table('14/metrics')
    b=table('14/means').set_index('model')
    check(14,a,'model',{m:(m,b.at[m,'acc']) for m in ['anchor','generated8']})
    a=table('15/ablation')
    b=table('15/paired')
    x=a[a.policy=='stack_early'].set_index(['dataset','seed']).sort_index()
    y=b[b['mode']=='paired'].set_index(['dataset','seed']).sort_index()
    assert x.index.equals(y.index) and len(x)==300
    equal(x[['correct','n']],y[['correct','n']])
    c=table('15/ablation_contrasts')
    levels={**dict(zip(c.left,c.mean_left)),**dict(zip(c.right,c.mean_right))}
    check(15,a,'policy',{m:(m,levels[m]) for m in ['stack_early','fixed']})
    a=table('16/metrics').query('shape=="R"')
    b=table('16/summary').query('shape=="R"').set_index('method')
    check(16,a,'method',{m:(m,b.at[m,'mean']) for m in ['joint','ridge']})
    choices=table('17/selector_checks').query('selector in ("pilot","hit")').drop(columns='n')
    a=choices.merge(table('17/scale'),left_on=['dataset','group','choice'],
                    right_on=['dataset','group','policy'],validate='many_to_one')
    assert len(a)==len(choices)==300
    equal(a.picked,100*a.correct/a.n)
    b=table('17/selector_summary').set_index('selector')
    check(17,a,'selector',{m:(m,b.at[m,'group_mean']) for m in ['pilot','hit']})
    mr=table('17/mrh').assign(arm='mrh')
    ref=table('17/scale_means').set_index('policy').at['mrh','source_mean']
    check(17,mr,'arm',{'mrh':('MR-Hydra',ref)})
    q=table('18/test_comparison').query('pool=="sealed"')
    a=[]
    b=table('18/summary').query('scope=="sealed"').set_index('method')
    methods=['mrs','direct','wide_radial_C','mrh']
    for m in methods:
        u=q[q[m].notna()].copy()
        a.append(u.assign(n=u.test,arm=m,correct=u[m+'_correct']))
        if m=='mrh':
            a.append(u.assign(n=u.test,arm='mrs_on_mrh',correct=u.mrs_correct))
    check(18,pd.concat(a),'arm',{**{m:(m,b.at[m,'avg']) for m in methods},
            'mrs_on_mrh':('MRS matched',b.at['mrh','avg_paired_mrs'])})
    print('Roadmap checks passed. Accuracy levels across stages have different denominators.')


if __name__=='__main__':
    main()
