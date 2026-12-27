"""Replay the development experiments; no final-cohort loader."""
from collections import Counter
import json
import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve as general
from tasks import RES,HERE,save,digest
from scale_tasks import DIR,DEVELOPMENT,SEED,cached,sample
from expand17 import restore,fit_bank,radial,BUDGETS,take
from circuits import mix,solve,ALPHA
from routing import screen_errors,subset,route
from stats_mrs import contrast


def recompute(d):
    yrows=json.loads((DIR/'extended'/f'{d}.json').read_text())
    official=json.loads((DIR/'mrh'/f'{d}.json').read_text())
    x,y,v,t,meta=sample(d)
    assert all(meta[k]==official[k]==yrows['meta'][k] for k in meta)
    # JSON has no dtype. np.argmax labels in this aeon run are 64-bit
    # even where NumPy defaults to a 32-bit integer for a Python list.
    u=np.asarray(official['predictions'],dtype=np.int64)
    assert digest(u)==official['hash'] and (t==u).sum()==official['correct']
    count=0
    maximum=0.
    total=0
    data={k:restore(d,k) for k in ['base','wide']}
    assert all(np.array_equal(a[2],y) and np.array_equal(a[3],t) for a in data.values())
    data['long']=fit_bank(x,v,BUDGETS['long'])[:2]
    for item in yrows['records']:
        policy=item['policy']
        key='wide' if policy=='C' else policy.split('_')[0]
        h,diag=data[key][:2]
        keys=[j for j in h if 'w_'+j in item]
        h=take(h,keys)
        if 'radial' in policy:
            h=radial(h,diag)
        weights=np.array([item['w_'+j] for j in keys])
        assert np.isfinite(weights).all() and min(weights)>=0 and abs(weights.sum()-1)<1.e-9
        if policy.endswith(('_equal','_R','_RH')) or policy=='C':
            expected=np.full(len(keys),1/len(keys))
        elif policy.endswith('_top2'):
            idx=subset(y.argmax(1),96)
            tmp=h if len(idx)==len(y) else fit_bank(x[idx],x[idx[:1]],BUDGETS['wide'])[0]
            expected=route(screen_errors(tmp,y[idx]),maximum=2)
        else:
            expected=route(screen_errors(h,y),rho=.9 if policy.endswith('_constant') else None)
        np.testing.assert_allclose(weights,expected,atol=1.e-9)
        k=mix(list(h.values()),weights)
        beta=general(k.k+np.eye(len(x))*ALPHA,y-y.mean(0),assume_a='gen')
        alt=k.l@beta+y.mean(0)
        pred=k.predict(y)
        maximum=max(maximum,abs(alt-pred).max())
        q=pred.argmax(1)
        assert digest(q)==item['hash'] and (q==t).sum()==item['correct']
        count+=1
        total+=int((q!=alt.argmax(1)).sum())
    assert count==20
    return dict(dataset=d,group=meta['group'],scale=count,checked_reference=1,
                max_gap=float(maximum),tie_breaks=total,case_predictions=(count+1)*len(t))


def scale():
    rows=[]
    for j,d in enumerate(DEVELOPMENT):
        rows.append(cached('audit',d,recompute))
        print('audit',j+1,d,flush=True)
    t=save(rows,'17/scale_checks')
    print('reference',t.checked_reference.sum(),'experiments',t.scale.sum(),'case_predictions',t.case_predictions.sum(),
          'tie changes',t.tie_breaks.sum(),'max',t.max_gap.max())


def forecasts():
    from predict17 import RECIPES,OPS,load_tables,train,predict,calibration,CHANNELS,Predictor,EXCLUDE
    tbl=load_tables()
    src=pd.read_csv(RES/'17/forecast_folds.csv')
    est=pd.read_csv(RES/'17/forecast.csv')
    time=pd.read_csv(RES/'17/forecast_cost.csv')
    actual=pd.read_csv(RES/'17/scale.csv').set_index(['dataset','policy'])
    ids=pd.MultiIndex.from_arrays([est.dataset,est.recipe])
    assert abs(actual.loc[ids].acc.values-est.value).max()<1.e-8
    assert abs(abs(est.pred-est.value)-est.mae).max()<1.e-7
    assert np.allclose(est.hit,(est.low<=est.value)&(est.high>=est.value))
    assert not est.duplicated(['dataset','recipe','mode']).any()
    assert src[src.role=='predict'].groupby('group').fold.nunique().max()==1
    assert est.groupby('group').fold.nunique().max()==1
    out=[]
    for i,f in src.groupby('fold'):
        ix={name:np.flatnonzero(np.isin(tbl['dev'],m.dataset)) for name,m in f.groupby('role')}
        assert sum(len(set(tbl['group'][j])) for j in ix.values())==88
        assert (f[f.role!='proper'].paper_train==0).all()
        md=train(tbl,ix['proper'])
        for mode in CHANNELS+['time']:
            test=ix['predict']
            q=predict(tbl,md,test,mode)
            z=time if mode=='time' else est[est['mode']==mode]
            col='estimated' if mode=='time' else 'pred'
            h=z[z.fold==i].pivot(index='dataset',columns='recipe',values=col).loc[tbl['dev'][test],list(RECIPES)]
            np.testing.assert_allclose(h,q,rtol=1.e-8,atol=1.e-7)
            if mode!='time':
                picks=z[(z.fold==i)&(z.chosen==1)].set_index('dataset').recipe.loc[tbl['dev'][test]]
                assert np.array_equal(picks,np.array(RECIPES)[q.argmax(1)])
            out.append(dict(fold=i,method=mode,forecasts=q.size,proper_sources=len(set(tbl['group'][ix['proper']])),
                   calibration_sources=len(set(tbl['group'][ix['calibrate']])),test_sources=len(set(tbl['group'][test])),
                   max_error=np.abs(h.to_numpy()-q).max()))
    saved=json.loads((HERE/'estimates.json').read_text())
    assert not (set(saved['fit_sources']+saved['cal_sources'])&EXCLUDE)
    fit=np.flatnonzero(np.isin(tbl['group'],saved['fit_sources']))
    cal=np.flatnonzero(np.isin(tbl['group'],saved['cal_sources']))
    md=train(tbl,fit)
    for mode,entry in saved['estimators'].items():
        p=Predictor.load(entry)
        np.testing.assert_allclose(p.coef,md[mode].coef,atol=1.e-8)
        assert calibration(tbl,md,cal,mode)==saved['bands'][mode]
    a=save(out,'17/forecast_checks')
    print('predictions',a.forecasts.sum(),'largest re-estimation difference',a.max_error.max())


if __name__=='__main__':
    if 'forecast' not in sys.argv:
        scale()
    if 'scale' not in sys.argv:
        forecasts()
