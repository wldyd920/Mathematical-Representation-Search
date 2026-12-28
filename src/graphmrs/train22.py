"""Generate the pre-fit study's supervised dataset from actual CPU fits."""
import argparse
import time
from shared import WORK,save,table,seedof,np,pd,digest
from programs import panels, Program
from data22 import stage_split,describe,fold22,order22
from execute import Candidate,TrialBank,warm
from threadpoolctl import threadpool_limits

CACHE=WORK/'trial22-v2'
CACHE.mkdir(exist_ok=True)


def run(d,repeat=False):
    path=CACHE/(d+('_repeat' if repeat else '')+'.csv')
    if path.exists():
        return pd.read_csv(path)
    x,y,q,t,s=stage_split(d)
    bank=TrialBank(x,y,q)
    programs,novel=panels()
    candidates=(programs+novel)
    if repeat:
        candidates=candidates[:4]+novel[:4]
    order=np.random.default_rng(seedof(d)).permutation(len(candidates))
    records=[]
    for ix in order:
        p=candidates[ix]
        if repeat:
            start=time.perf_counter()
            model=Candidate(p).fit(x,y)
            seconds=time.perf_counter()-start
            labels=model.predict(q)
            log=dict(fit=seconds,elapsed=time.perf_counter()-start,feature_bytes=model.feature_bytes)
        else:
            labels,log=bank.fit_one(p)
        correct=labels==t
        records.append(dict(dataset=d,fold=fold22(d),program=p.code,
            seen=int(p in programs),hits=correct.sum(),n=len(correct),accuracy=correct.mean(),
            pred_hash=digest(labels.astype('<i8').tobytes()),**log))
    frame=pd.DataFrame(records)
    dest=path.with_suffix('.tmp')
    frame.to_csv(dest,index=False,float_format='%.12g')
    dest.replace(path)
    return frame


def summarize():
    allruns=pd.concat([pd.read_csv(CACHE/(d+'.csv')) for d in order22()])
    assert len(allruns)==5600 and not allruns.duplicated(['dataset','program']).any()
    assert np.allclose(allruns.accuracy,allruns.hits/allruns.n)
    save('22/measurements',allruns.sort_values(['dataset','program']))
    rows,context=[],[]
    for d in order22():
        x,y,_,_,s=stage_split(d)
        rows.append(dict(**s,fold=fold22(d)))
        context.append(dict(dataset=d,**{'z'+str(i):v for i,v in enumerate(describe(x,y))}))
    save('22/splits',rows)
    save('22/context',context)
    repeats=pd.concat([pd.read_csv(CACHE/(d+'_repeat.csv')) for d in order22()[:5]])
    df=allruns.merge(repeats,on=['dataset','program'],suffixes=('_trial','_standalone'))
    assert len(df)==40
    print('cached vs independent labels',sum(df.pred_hash_trial==df.pred_hash_standalone),len(df))
    assert (df.pred_hash_trial==df.pred_hash_standalone).all()
    save('22/refit',df)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--worker',type=int,default=0)
    a.add_argument('--workers',type=int,default=1)
    a.add_argument('--summary',action='store_true')
    args=a.parse_args()
    if args.summary:
        summarize()
        return
    with threadpool_limits(1):
        warm()
        for i,d in enumerate(order22()):
            if i%args.workers!=args.worker:
                continue
            t=time.perf_counter()
            run(d)
            if i<5:
                run(d,True)
            print(i,d,round(time.perf_counter()-t,2),flush=True)


if __name__=='__main__':
    main()
