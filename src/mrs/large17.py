"""Stress test the real projection limit without opening an independent test split."""
import json
import gc
import sys
import time
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
from tasks import dev,digest,RES,save,origin,cases
from scale_tasks import cached,indices
from runtime17 import FOLD_DIR,parameters
from routing import subset
from mrs import MRSClassifier
from resources import Memory


def check(d):
    x,y=dev(d)
    _,j,_=indices(x,y)
    _,ii=np.unique(cases(x),return_index=True)
    i=np.setdiff1d(ii,j)
    assert len(i)>1536 and not np.intersect1d(i,j).size
    a,v=x[i],x[j]
    classes,labels=np.unique(y[i],return_inverse=True)
    t=np.searchsorted(classes,y[j])
    ix=subset(labels,1536,1704)
    sub=FOLD_DIR/f'{int(folds[d])}.json'
    out=[]
    def train(name,recipe,u,targets,m,auto=False):
        gc.collect()
        with Memory() as mem:
            start=time.perf_counter()
            model=MRSClassifier(recipe,m,parameters=sub).fit(u,targets,include_estimates=auto)
            elapsed=time.perf_counter()-start
            tic=time.perf_counter()
            z=model.decision_function(v)
            pred=time.perf_counter()-tic
        with tempfile.TemporaryDirectory(prefix='mrs-limit-') as td:
            file=Path(td)/'test.npz'
            model.save(file)
            restored=MRSClassifier.load(file)
            scores=restored.decision_function(v)
            err=float(abs(scores-z).max())
            assert err<1.e-7 and np.array_equal(z.argmax(1),scores.argmax(1))
            size=file.stat().st_size
        chosen=z.argmax(1)
        hit=int((chosen==t).sum())
        r=model.report_
        print(d,name,model.recipe_,len(u),round(elapsed+pred,3),flush=True)
        out.append(dict(dataset=d,group=origin(d),mode=name,recipe=model.recipe_,fit=len(u),test=len(t),m=r['landmarks'],
              tr=digest(i[ix] if name=='subset' else i),va=digest(j),basis=digest(i[ix] if name=='subset' else
                        i[subset(targets,m,1704)]),correct=hit,acc=100*hit/len(t),hash=digest(chosen),
              seconds=elapsed+pred,fit_s=elapsed,input_s=r['pilot_and_input_s'],model_s=r['model_s'],predict_s=pred,
              summary_s=r['forecast']['fit_seconds'] if auto else None,
              forecast_pct=r['forecast']['expected_pct'] if auto else None,check=err,size_mib=size/2**20,
              sampled_mib=mem.sampled_mib,increment_mib=mem.increment_mib,weights=json.dumps(model.weights_)))
        return model.recipe_,model.weights_
    key,W=train('auto', 'auto',a,labels,1536,True)
    _,W2=train('subset',key,a[ix],labels[ix],1536)
    assert out[0]['basis']==out[1]['basis']
    np.testing.assert_allclose(list(W.values()),list(W2.values()),atol=1.e-9)
    train('project384',key,a,labels,384)
    if len(a)<=4096:
        train('direct',key,a,labels,len(a))
    return out


if __name__=='__main__':
    splits=pd.read_csv(RES/'17/scale_splits.csv')
    P=pd.read_csv(RES/'17/forecast_folds.csv')
    folds=P[P.role=='predict'].set_index('dataset').fold
    if not all((FOLD_DIR/f'{i}.json').exists() for i in range(5)):
        parameters()
    results=[]
    for d in splits[splits.source_rows>1536].dataset:
        results.extend(cached('large',d,check))
    out=save(results,'17/large')
    print(out.pivot(index='dataset',columns='mode',values='acc').round(4))
