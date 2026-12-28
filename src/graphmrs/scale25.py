"""Supplementary, locked full-training sensitivity on AustraliaRainfall_disc only."""
import time
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from shared import save,table,digest,OUT,shafile,pd
from execute import Candidate,Program,Block,view,assemble
from panel25 import train,query,DATASET_SEED
from outer25 import Peak,name

TASK="AustraliaRainfall_disc"
P=Program(0,1,1,2)


def forests(x,y,q):
    # Passing one RandomState advances exactly as one call to BaseEnsemble._make_estimator.
    rng=np.random.RandomState(DATASET_SEED)
    proba=np.zeros((len(q),len(np.unique(y))),float)
    seeds=[]
    tfit=tpred=0.
    for step in range(0,300,12):
        t=time.perf_counter()
        m=ExtraTreesClassifier(n_estimators=12,random_state=rng,n_jobs=1,max_features='sqrt').fit(x,y)
        seeds.extend([t.random_state for t in m.estimators_])
        tfit+=time.perf_counter()-t
        start=time.perf_counter()
        for tr in m.estimators_:
            proba+=tr.predict_proba(q)
        tpred+=time.perf_counter()-start
        del m
        if len(y)>100000 and (step+12)%60==0:
            print('full train',step+12,round(tfit,2),flush=True)
    return proba/300.,seeds,tfit,tpred


def design(x,q):
    blocks=[Block(i,full=True) for i in (0,1)]
    a=assemble([b.fit(x) for b in blocks],P.join,P.head,True)
    c=assemble([b.apply(q) for b in blocks],P.join,P.head,True)
    return a,c


def test():
    rng=np.random.default_rng(333)
    x=rng.normal(size=(90,3,24)).astype('f4')
    y=np.arange(len(x))%4
    q=rng.normal(size=(47,3,24)).astype('f4')
    m=Candidate(P,full=True,seed=DATASET_SEED).fit(x,y)
    a,v=design(x,q)
    p,seeds,_,_=forests(a,y,v)
    ref=m.classifier.predict_proba(m.transform(q))
    assert seeds==[t.random_state for t in m.classifier.estimators_]
    assert np.array_equal(p,ref) and np.array_equal(p.argmax(1),m.predict(q))
    return np.max(abs(p-ref))


def run():
    err=test()
    plan=table(name(TASK,'selection'))
    assert plan[plan.method=='D'].program.item()==P.code
    x,y,_,_=train(TASK)
    q,_=query(TASK)
    with Peak() as rss:
        start=time.perf_counter()
        a,c=design(x,q)
        prep=time.perf_counter()-start
        p,seeds,fit,pred=forests(a,y,c)
        labels=p.argmax(1)
    dest=OUT/'25'/TASK/'full.csv.gz'
    pd.DataFrame(dict(row=np.arange(len(q)),D_full=labels)).to_csv(dest,index=False,lineterminator='\n',
          compression=dict(method='gzip',mtime=0))
    print(save(name(TASK,'sensitivity'),[dict(dataset=TASK,program=P.code,n=len(y),test_n=len(q),
         test_max_error=err,trees=len(seeds),elapsed_prepare_both=prep,fit=fit,predict=pred,
         peak_bytes=rss.peak,file=dest.name,sha256=shafile(dest))]))


if __name__=='__main__':
    with threadpool_limits(1):
        run()
