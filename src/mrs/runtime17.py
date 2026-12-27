"""Round trip and compare every source-held classifier with the stored 17.2/3 path."""
import gc
from pathlib import Path
import time
import json
import tempfile
import sys
import numpy as np
import pandas as pd
from tasks import RES,save,digest
from scale_tasks import DEVELOPMENT,sample,cached,DIR
from expand17 import restore,radial
from predict17 import RECIPES,train,calibration,load_tables,CHANNELS,OPS
from forecast import aggregate,branches
from resources import Memory
from mrs import MRSClassifier

FOLD_DIR=DIR/'runtime-params'
FOLD_DIR.mkdir(exist_ok=True)


def parameters():
    t=load_tables()
    s=pd.read_csv(RES/'17/forecast_folds.csv')
    for i,g in s.groupby('fold'):
        get=lambda k:np.flatnonzero(np.isin(t['dev'],g[g.role==k].dataset))
        proper,cal,test=[get(k) for k in ['proper','calibrate','predict']]
        assert not set(t['group'][test])&set(t['group'][np.r_[proper,cal]])
        model=train(t,proper)
        params=dict(version=1,recipes=list(RECIPES),estimators={k:v.export() for k,v in model.items() if k!='mean'},
                    mean=model['mean'].tolist(),
                    bands={m:calibration(t,model,cal,m) for m in CHANNELS+['time']})
        (FOLD_DIR/f'{i}.json').write_text(json.dumps(params,allow_nan=False))


def one(d):
    x,Y,v,t,meta=sample(d)
    y=Y.argmax(1)
    path=FOLD_DIR/f'{int(chosen.loc[d,"fold"])}.json'
    prior=chosen.loc[d]
    gc.collect()
    with Memory() as mem:
        start=time.perf_counter()
        model=MRSClassifier(parameters=path).fit(x,y)
        fit=time.perf_counter()-start
        start=time.perf_counter()
        z=model.decision_function(v)
        sec=time.perf_counter()-start
    k=model.recipe_
    if k!=prior.recipe:
        raise ValueError((d,k,prior.recipe,model.candidates_))
    e=float(abs(model.report_['forecast']['expected_pct']-prior.pred))
    assert e<1.e-6,(d,k,e)
    trial=source.loc[(d,k)]
    p=z.argmax(1)
    assert digest(p)==trial['hash'],(d,k,'label',digest(p),trial['hash'])
    assert (p==t).sum()==trial.correct and abs((p==t).mean()*100-prior.value)<1.e-6
    h,q,Y2,t2=restore(d,k.split('_')[0])
    assert np.array_equal(Y,Y2) and np.array_equal(t,t2)
    if 'radial' in k:
        h=radial(h,q)
    raw=aggregate(h,Y,k).predict(Y)
    delta=float(np.max(abs(raw-z)))
    assert delta<1.e-7,(d,k,'kernel',delta)
    with tempfile.TemporaryDirectory(prefix='mrs-17-check-') as tmp:
        f=Path(tmp)/'model.npz'
        tic=time.perf_counter()
        model.save(f)
        saved=time.perf_counter()-tic
        size=f.stat().st_size
        tic=time.perf_counter()
        back=MRSClassifier.load(f)
        loaded=time.perf_counter()-tic
        match=back.decision_function(v)
        restore_error=float(np.max(abs(z-match)))
        assert restore_error<1.e-7 and digest(match.argmax(1))==trial['hash']
        j=np.unique(np.linspace(0,len(v)-1,3,dtype=int))
        singleton=np.vstack([back.decision_function(v[u:u+1]) for u in j])
        single_error=float(np.max(abs(singleton-z[j])))
        assert single_error<1.e-7 and np.array_equal(singleton.argmax(1),p[j]),(d,k,'batch',single_error)
    return dict(dataset=d,group=meta['group'],fold=int(prior.fold),recipe=k,fit=len(x),test=len(v),
           correct=int((p==t).sum()),acc=float(100*(p==t).mean()),hash=digest(p),check_cases=len(j),
           forecast=prior.pred,post=model.report_['after_fit']['expected_pct'],estimate=prior.seconds,
           projected_s=model.report_['forecast']['fit_seconds'],
           reselection_error=e,representation_error=delta,reload_error=restore_error,batch_error=single_error,
           fit_s=fit,predict_s=sec,total_s=fit+sec,selection_s=model.report_['pilot_and_input_s'],
           model_s=model.report_['model_s'],size_bytes=size,save_s=saved,load_s=loaded,
           sampled_mib=mem.sampled_mib,start_mib=mem.start_mib,increment_mib=mem.increment_mib)


def report(z):
    from stats_mrs import contrast,interval
    ref=pd.read_csv(RES/'17/mrh.csv')
    q=z.merge(ref[['dataset','total_s','train_s','predict_s','acc']].rename(columns={
            'total_s':'ref_total','train_s':'ref_train','predict_s':'ref_predict','acc':'reference'}),
              on='dataset',validate='1:1')
    print('maximum deviation',z[['representation_error','reload_error','batch_error','reselection_error']].max())
    print('mean accuracy',z.groupby('group').acc.mean().mean(),z.acc.mean())
    print('median seconds, MiB',q[['fit_s','predict_s','total_s','ref_total','sampled_mib','increment_mib']].median())
    out=[]
    for name,g in [('all',q),('small',q[q.fit<=96]),('large',q[q.fit>96]),
                   ('linear',q[~q.recipe.str.contains('radial')]),('radial',q[q.recipe.str.contains('radial')])]:
        ratio=g.ref_total/g.total_s
        lo,hi=interval(g.assign(ratio=ratio).groupby('group').ratio.median(),stat='median')
        out.append(dict(subset=name,datasets=len(g),sources=g.group.nunique(),speed=ratio.median(),
              speed_source=g.assign(ratio=ratio).groupby('group').ratio.median().median(),low=lo,high=hi,
              faster=(ratio>1).sum(),size_mib=g.size_bytes.median()/2**20,
              max_file=g.size_bytes.max()/2**20,increment_mib=g.increment_mib.median(),time=g.total_s.median(),
              input_and_selection=g.selection_s.median(),pct_error=abs(g.forecast-g.acc).mean(),
              time_factor=np.maximum(g.projected_s/g.fit_s,g.fit_s/g.projected_s).median()))
    print(save(out,'17/runtime_groups').round(3).to_string(index=False))


if __name__=='__main__':
    parameters()
    f=pd.read_csv(RES/'17/forecast.csv')
    chosen=f[(f['mode']=='pilot')&(f.chosen==1)].set_index('dataset')
    source=pd.read_csv(RES/'17/scale.csv').set_index(['dataset','policy'])
    rows=[]
    for i,d in enumerate(DEVELOPMENT):
        r=cached('runtime',d,one)
        rows.append(r)
        print(i+1,d,r['recipe'],round(r['total_s'],2),flush=True)
    report(save(rows,'17/runtime'))
