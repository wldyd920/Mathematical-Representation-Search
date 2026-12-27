"""Independent-cohort tests of predicted absolute score, selection, and training costs."""
import numpy as np
import pandas as pd
from score18 import RECIPES,PHASE,conditions,save,rd
from stats_mrs import contrast,interval,holm
from estimator import load_params
from lock18 import verify

FORECASTS=['mean','paper','static','mixed','landmark','pilot','pilot_hit']


def calc():
    verify()
    cfg=load_params()
    q=rd('test_comparison')
    tab=rd('test_metrics').set_index(['dataset','method'])
    scores=rd('estimates').set_index(['dataset','recipe'])
    estimates=[];plans=[];cost=[]
    for r in q.itertuples():
        d=r.dataset
        g=scores.loc[d].loc[list(RECIPES)]
        metric=tab.loc[d].loc[list(RECIPES)]
        a=metric.accuracy.to_numpy()
        meta=dict(dataset=d,pool=r.pool,group=r.group,train=r.train)
        for method in FORECASTS:
            p=g[method].to_numpy()
            k=p.argmax()
            width=cfg['bands'].get(method,{}).get('all',np.nan)
            lo=np.maximum(0,p-width); hi=np.minimum(100,p+width)
            if method in ['pilot','pilot_hit']:
                policy='mrs' if method=='pilot' else 'direct'
                j=tab.loc[(d,policy)]
                assert RECIPES[k]==j.recipe and abs(a[k]-j.accuracy)<1.e-7
            err=abs(p-a)
            for i,name in enumerate(RECIPES):
                estimates.append(dict(**meta,method=method,recipe=name,picked=int(k==i),
                    estimate=p[i],accuracy=a[i],absolute=err[i],residual=p[i]-a[i],
                    low=lo[i],high=hi[i],covered=bool(lo[i]<=a[i]<=hi[i]) if np.isfinite(width) else None))
            plans.append(dict(**meta,method=method,picked=RECIPES[k],mae=err.mean(),bias=(p-a).mean(),
                    centered_mae=abs((p-p.mean())-(a-a.mean())).mean(),pred=p[k],accuracy=a[k],
                    regret=a.max()-a[k],picked_mae=err[k],top=int(a.max()-a[k]<1.e-7),
                    hit=float(lo[k]<=a[k]<=hi[k]) if np.isfinite(width) else np.nan,
                    hit_all=float(((lo<=a)&(a<=hi)).all()) if np.isfinite(width) else np.nan,
                    picks_width=hi[k]-lo[k]))
        b=np.exp(cfg['bands']['time']['all'])
        for i,name in enumerate(RECIPES):
            pred=g.time.iloc[i]; wall=metric.fit_s.iloc[i]
            cost.append(dict(**meta,recipe=name,estimate=pred,seconds=wall,abs_factor=max(pred/wall,wall/pred),
                    ratio=wall/pred,lower=pred/b,upper=pred*b,covered=pred/b<=wall<=pred*b))
    save(estimates,'18/forecast')
    p=save(plans,'18/forecasts_by_task')
    t=save(cost,'18/forecast_seconds')
    out=[]; pairs=[];runtime=[]
    for key,ids in conditions(q).items():
        if ids.empty:
            continue
        z=p[p.dataset.isin(ids.dataset)]
        s=t[t.dataset.isin(ids.dataset)]
        for m,g in z.groupby('method',sort=False):
            fields=['mae','bias','centered_mae','picked_mae','accuracy','regret','top','hit','hit_all','picks_width']
            out.append(dict(scope=key,method=m,datasets=len(g),sources=g.group.nunique(),
                         **g.groupby('group')[fields].mean().mean().to_dict()))
        elapsed=ids.set_index('dataset')
        observed=tab.xs('mrs',level='method').loc[elapsed.index].fit_s
        runtime.append(dict(scope=key,datasets=len(ids),median=s.abs_factor.median(),p90=s.abs_factor.quantile(.9),
                       signed_median=s.ratio.median(),coverage=s.covered.mean(),all_coverage=s.groupby('group').covered.min().mean(),
                       selected_time_factor=np.maximum(observed/elapsed.fit_seconds,elapsed.fit_seconds/observed).median(),
                       selected_coverage=((observed>=elapsed.lower_seconds)&(observed<=elapsed.upper_seconds)).mean()))
        for target in ['mae','regret','picked_mae']:
            w=z.pivot(index=['dataset','group'],columns='method',values=target).reset_index()
            for l,k in [('static','pilot'),('static','mixed'),('static','paper'),('landmark','pilot'),
                        ('pilot_hit','pilot'),('mean','pilot'),('mean','static')]:
                result=dict(scope=key,target=target,**contrast(w,l,k))
                if key=='sealed' and target=='mae' and l=='static' and k in ['pilot','mixed']:
                    result['passed']=result['low']>0 and result['group_mean']>=(1 if k=='pilot' else .5)
                pairs.append(result)
    m=save(out,'18/forecast_summary')
    f=save(pairs,'18/forecast_contrasts')
    tm=save(runtime,'18/forecast_timing')
    print(m[m.scope=='sealed'].round(3).to_string(index=False))
    print(f[f.passed.notna()][['left','right','group_mean','low','high','passed']].round(3).to_string(index=False))
    print(tm[tm.scope.isin(['small','large','sealed'])].round(3).to_string(index=False))


if __name__=='__main__':
    calc()
