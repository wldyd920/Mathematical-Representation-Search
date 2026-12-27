"""Synthetic checks for the reporting code; no benchmark loader or score files are used."""
import io
import contextlib
from unittest.mock import patch
import numpy as np
import pandas as pd
import score18 as score
import performance18 as forecast


def fixture():
    rng=np.random.default_rng(1801)
    tasks=[f'demo{i:02}' for i in range(32)]
    labels={};pred=[];inputs=[];measures=[];grid=[]
    for i,d in enumerate(tasks):
        t=rng.integers(0,3,size=30,dtype=np.int32)
        labels[d]=(t,np.array(['0','1','2']))
        pool='sealed' if i<30 else 'oracle'
        x=dict(dataset=d,group=d,pool=pool,channels=1 if i<8 else 4,train=100+100*i,test=len(t),overlap=2,
               classes_hash=score.digest(labels[d][1]))
        inputs.append(x)
        orig={k:np.where(rng.random(len(t))<.6,t,rng.integers(0,3,len(t))).astype(np.int32) for k in score.RECIPES}
        best=i%8
        other=(i+1)%8
        for j,k in enumerate(score.RECIPES):
            row={tag:rng.uniform(50.,75.) for tag in forecast.FORECASTS}
            row['pilot']=90. if j==best else 72.
            row['pilot_hit']=83. if j==other else 67.
            grid.append(dict(dataset=d,recipe=k,time=.9,**row))
        orig['mrs']=orig[score.RECIPES[best]]
        orig['direct']=orig[score.RECIPES[other]]
        orig['mrh']=t.copy()
        if i==23:
            del orig['mrh']
            orig['mrh_limited']=t.copy()
            orig['mrs_limited']=orig['mrs'].copy()
        pred.append(pd.DataFrame(dict(dataset=d,case=np.arange(len(t)),overlap=(np.arange(len(t))<2).astype(int),**orig)))
        for k,p in orig.items():
            subset=k.endswith('_limited')
            name=k.removesuffix('_limited')
            choice=score.RECIPES[best] if name=='mrs' else score.RECIPES[other] if name=='direct' else name
            for rep in range(3 if k in ('mrs','direct','mrh') else 1):
                secs=(.5 if k=='mrs' else 1.2)+rep*.11
                measures.append(dict(dataset=d,method=name,recipe=choice,repetition=rep,pool=pool,group=d,
                      fit=100 if subset else x['train'],test=len(t),limited=subset,hash=score.digest(p),
                      total_s=secs,fit_s=secs*.7,predict_s=secs*.3,sampled_mib=3.,start_mib=1.,increment_mib=2.,
                      process_mib=4.,estimate=90.,lower_pct=45.,upper_pct=100.,post=91.,pilot_n=96,
                      basis=100,fit_seconds=1.,lower_seconds=.1,upper_seconds=3.))
    refs={('uv','test'):pd.DataFrame({'0':[.5]*32},index=tasks),
          ('mv','test'):pd.DataFrame({'0':[.5]*32},index=tasks)}
    return labels,refs,dict(commitments=pd.DataFrame(measures),predictions=pd.concat(pred),inputs=pd.DataFrame(inputs),
                     estimates=pd.DataFrame(grid))


def main():
    labels,refs,records=fixture()
    def save(table,name,*args):
        k=name.split('/')[-1]
        records[k]=pd.DataFrame(table)
        return records[k]
    patches=[
        patch.object(score,'verify',lambda:True),patch.object(score,'rd',records.get),
        patch.object(score,'labels_for',labels.get),patch.object(score,'references',lambda:refs),
        patch.object(score,'save',save),patch.object(forecast,'save',save),
        patch.object(forecast,'rd',records.get),patch.object(forecast,'verify',lambda:True)]
    with contextlib.ExitStack() as stack:
        for manager in patches:
            stack.enter_context(manager)
        with contextlib.redirect_stdout(io.StringIO()):
            q,m=score.cases()
            score.analyze(q,m)
            forecast.calc()
    assert len(q)==32 and len(m)==32*11+1
    assert q.mrh.count()==31 and (q.mrh.dropna()==100).all()
    assert (q.best==50).all() and (q.mrs_s==.61).all()
    s=records['summary']
    assert s[(s.scope=='sealed')&(s.method=='mrh')].n.item()==29
    assert s[(s.scope=='sealed')&(s.method=='mrs')].n.item()==30
    g=records['forecast_summary']
    vals=g[(g.scope=='sealed')&(g.method=='pilot')]
    assert abs(vals.accuracy.item()-q[q.pool=='sealed'].mrs.mean())<1.e-9
    assert len(records['forecast'])==32*8*len(forecast.FORECASTS)
    print('OK',len(q),'synthetic datasets, partial coverage, predictions, metrics and folds')


if __name__=='__main__':
    main()
