"""Same-row reference model using the unmodified aeon classifier in a separate process."""
import numpy as np
import random
import time
import torch
import aeon
import gc
import warnings
from aeon.classification.convolution_based import MultiRocketHydraClassifier
from scale_tasks import SEED,sample,cached,DEVELOPMENT,digest,save,DIR

torch.set_num_threads(1)
assert aeon.__version__=='1.3.0'


def fit_predict(x,y,v,seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    estimator=MultiRocketHydraClassifier(n_jobs=1,random_state=seed)
    start=time.perf_counter()
    estimator.fit(x,y)
    middle=time.perf_counter()
    p=estimator.predict(v)
    finish=time.perf_counter()
    return p,middle-start,finish-middle,float(estimator.classifier.alpha_)


def warmup():
    rows=[]
    for c in [1,3]:
        a=np.random.default_rng(11).normal(size=(36,c,48))
        y=np.tile(np.arange(3),8)
        check=[]
        for i in range(2):
            pred,train,predict,alpha=fit_predict(a[:24],y,a[24:])
            check.append(pred)
            rows.append(dict(channels=c,run=i,fit=train,predict=predict,alpha=alpha,hash=digest(pred)))
        assert np.array_equal(*check)
    return rows


def one(d):
    x,Y,v,t,meta=sample(d)
    warnings_log=[]
    with warnings.catch_warnings(record=True) as w:
        pred,train,predict,alpha=fit_predict(x,Y.argmax(1),v)
        warnings_log=sorted(set(u.category.__name__ for u in w))
    assert np.isfinite(pred).all() and len(t)==len(pred)
    assert digest(x)==meta['xhash'] and digest(v)==meta['vhash']
    hit=int((pred==t).sum())
    return dict(**meta,train_s=train,predict_s=predict,total_s=train+predict,alpha=alpha,
            warnings='|'.join(warnings_log),correct=hit,acc=100*hit/len(t),hash=digest(pred),
            predictions=pred.tolist())


if __name__=='__main__':
    save(warmup(),'17/mrh_warmup')
    results=[]
    for j,d in enumerate(DEVELOPMENT):
        row=cached('mrh',d,one)
        item={k:v for k,v in row.items() if k!='predictions'}
        print(j+1,d,round(item['total_s'],2),flush=True)
        results.append(item)
        gc.collect()
    q=save(results,'17/mrh')
    print('group average',q.groupby('group').acc.mean().mean(),'task average',q.acc.mean())
