"""Post hoc diagnostics on already committed forecasts; no parameter fitting or new policy."""
import sys
import numpy as np
import pandas as pd
from lock18 import verify,RECIPES
from performance18 import FORECASTS
from score18 import rd
from stats_mrs import interval
from tasks import save

FIXED=RECIPES.index('wide_radial_C')
NAMES=['rank','rank_halfpp','rank_two']


def quantities(counts,n,p):
    """Absolute and relative error terms and accuracy of pairwise preferences."""
    actual=100.*np.asarray(counts)/n
    delta=p-actual
    center=delta.mean()
    loss=dict(mse=np.mean(delta**2),level=center**2,
              ordering=np.mean((delta-center)**2),absolute=np.mean(abs(delta)))
    assert np.isclose(loss['mse'],loss['level']+loss['ordering'])
    a,b=np.triu_indices(len(p),1)
    ground=counts[a]-counts[b]
    pred=p[a]-p[b]
    same=np.abs(pred)<1.e-9
    matches=np.where(same,.5,(np.sign(ground)==np.sign(pred)).astype(float))
    for name,ok in zip(NAMES,[ground!=0,abs(ground)*200>=n,abs(ground)>=2]):
        loss[name+'_n']=ok.sum()
        loss[name]=100.*matches[ok].mean() if ok.any() else np.nan
    return loss


def inspect():
    verify()
    base=rd('test_comparison').query('pool=="sealed"')
    stored=rd('estimates').set_index(['dataset','recipe'])
    actual=rd('forecasts_by_task').set_index(['dataset','method'])
    assert len(base)==base.group.nunique()==30
    results=[];effects=[]
    for row in base.itertuples():
        d=row.dataset
        counts=np.array([getattr(row,r+'_correct') for r in RECIPES])
        rate=100.*counts/row.test
        grid=stored.loc[d].loc[list(RECIPES)]
        for m in FORECASTS:
            p=grid[m].to_numpy()
            vals=quantities(counts,row.test,p)
            record=actual.loc[d,m]
            k=p.argmax()
            assert RECIPES[k]==record.picked and abs(record.mae-vals['absolute'])<1.e-6
            assert abs(rate[k]-record.accuracy)<1.e-6
            results.append(dict(dataset=d,group=row.group,method=m,**vals))
            if m=='pilot':
                assert RECIPES[k]==row.mrs_pick and counts[k]==row.mrs_correct
                effects.append(dict(dataset=d,group=row.group,test=row.test,pick=RECIPES[k],
                           changed=k!=FIXED,estimate=p[k],expected_fixed=p[FIXED],
                           max_ties=int((p==p.max()).sum()),at_ceiling=int((p==100.).sum()),
                           predicted_margin=p[k]-p[FIXED],mrs=rate[k],fixed=rate[FIXED],
                           actual_margin=rate[k]-rate[FIXED],hit_diff=counts[k]-counts[FIXED],
                           missed=rate.max()-rate[k],available_over_fixed=rate.max()-rate[FIXED]))
    table=save(results,'18/error_parts','%.14g')
    a=pd.DataFrame(effects)
    assert len(a)==30
    a['without_this']=(a.actual_margin.sum()-a.actual_margin)/(len(a)-1)
    save(a.sort_values('actual_margin'),'18/decision_effects','%.14g')
    rows=[];pairs=[];choices=[]
    for method in FORECASTS:
        q=table[table.method==method].sort_values('group')
        row=dict(method=method,sources=q.group.nunique(),mae=q.absolute.mean(),mse=q.mse.mean(),
                task_level_mse=q.level.mean(),relative_mse=q.ordering.mean(),
                level_rms=np.sqrt(q.level.mean()),relative_rms=np.sqrt(q.ordering.mean()))
        for name in NAMES:
            t=q[name].dropna()
            assert len(t)>0
            lo,hi=interval(t)
            row.update({name:t.mean(),name+'_tasks':len(t),name+'_pairs':q[name+'_n'].sum(),
                        name+'_low':lo,name+'_high':hi})
        rows.append(row)
    for m in FORECASTS:
        if m=='pilot':
            continue
        for name in ['mse','level','ordering',*NAMES]:
            pivot=table.pivot(index='group',columns='method',values=name)
            v=(pivot['pilot']-pivot[m]).dropna()
            lo,hi=interval(v)
            pairs.append(dict(quantity=name,left='pilot',method=m,n=len(v),difference=v.mean(),low=lo,high=hi))
    # Added after seeing multiple maxima at 100 and a discrepancy for legacy paper signals.
    for name in ['ordering',*NAMES]:
        pivot=table.pivot(index='group',columns='method',values=name)
        v=(pivot['mixed']-pivot['static']).dropna()
        lo,hi=interval(v)
        pairs.append(dict(quantity=name,left='mixed',method='static',n=len(v),
                          difference=v.mean(),low=lo,high=hi))
    tied=a.changed&(a.max_ties>1)&(a.at_ceiling>1)
    biggest=a.actual_margin.idxmin()
    for scope,t in [('all',a),('changed',a[a.changed]),('same',a[~a.changed]),
            ('ceiling_tie',a[tied]),('changed_no_ceiling_tie',a[a.changed&~tied]),
            ('lowest_delta',a.loc[[biggest]]),
            ('without_both',a[(~tied)&(a.index!=biggest)])]:
        lo,hi=interval(t.sort_values('group').actual_margin)
        choices.append(dict(scope=scope,n=len(t),predicted=t.predicted_margin.mean(),
              actual=t.actual_margin.mean(),low=lo,high=hi,better=(t.hit_diff>0).sum(),
              worse=(t.hit_diff<0).sum(),equal=(t.hit_diff==0).sum(),
              hits=t.hit_diff.sum(),contribution=t.actual_margin.sum()/len(a),
              lost_pp=-t.actual_margin.clip(upper=0).sum()/len(a),
              gain_pp=t.actual_margin.clip(lower=0).sum()/len(a),
              missed=t.missed.mean(),available=t.available_over_fixed.mean()))
    summary=save(rows,'18/error_summary','%.14g')
    save(pairs,'18/error_contrasts','%.14g')
    decision=save(choices,'18/decision_summary','%.14g')
    print(summary['method mae task_level_mse relative_mse level_rms relative_rms rank rank_halfpp rank_two'.split()].round(3).to_string(index=False))
    print(decision.round(3).to_string(index=False))


def check():
    # Three correct predictions, two ties between unequal candidates. The true tie carries no weight.
    a=quantities(np.array([5,6,7,7]),10,np.array([50.,60.,60.,60.]))
    assert a['rank_n']==5 and a['rank_two_n']==2 and a['rank_halfpp_n']==5
    assert a['rank']==80 and a['rank_two']==100
    z=quantities(np.array([1,1,1]),1000,np.zeros(3))
    assert np.isnan(z['rank']) and z['rank_n']==0
    z=quantities(np.array([1,2,6]),1000,np.array([1.,1.,1.]))
    assert z['rank']==50 and z['rank_halfpp_n']==1 and z['rank_two_n']==2
    print('Ties, case count and percentage-point thresholds OK')


if __name__=='__main__':
    check()
    if 'test' not in sys.argv:
        inspect()
