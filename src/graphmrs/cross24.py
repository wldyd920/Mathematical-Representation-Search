"""Counterfactual comparison at inference only. No weight or hyperparameter changes."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau
from shared import save,table,WORK,OUT,seedof
from policy import UNIVERSE,KNOWN
from feedback import ARMS,SEEDS,restore
from predictor import predict
from data22 import stage_split,describe,reps
from grid24 import check
from inference import contrast
from threadpoolctl import threadpool_limits
from collections import defaultdict


def choose(g,p):
    """Gumbel top-16 without replacement, same noise across conditions."""
    v=g+np.log(.8*p/p.sum()+.2/len(p))
    ids=np.argpartition(-v,kth=15,axis=1)[:,:16]
    order=np.argsort(-np.take_along_axis(v,ids,axis=1),axis=1,kind='stable')
    return np.take_along_axis(ids,order,axis=1)


def evaluate():
    df=check()
    prior=table('22/measurements')
    anchor=prior[prior.seen==1].groupby('program').accuracy.mean().idxmax()
    i0=next(i for i,p in enumerate(UNIVERSE) if p.code==anchor)
    summaries,choices=[],[]
    contexts={}
    for d in reps('transfer'):
        x,y,*_=stage_split(d)
        contexts[d]=describe(x,y)
    combos={k:(k,k) for k in ARMS}
    combos.update(dict(DA=('D','A'),AD=('A','D'),UA=('U','A'),UD=('U','D')))
    for seed in SEEDS:
        nets={k:restore(WORK/'runs24-v2'/f'{k}_{seed}_18.npz') for k in ARMS}
        for d,z in contexts.items():
            subset=df[df.dataset==d].sort_values('index')
            assert list(subset.program)==[p.code for p in UNIVERSE]
            acc=100*subset.hits.values/subset.n.values
            perf=100*float(subset.hits.sum()/subset.n.sum())
            g=np.random.default_rng(seedof((seed,d,'cross24'))).gumbel(size=(512,len(UNIVERSE)))
            bank={}
            probs={'U':np.ones(len(UNIVERSE))/len(UNIVERSE)}
            for k,(pred,gen) in nets.items():
                probs[k]=gen.probabilities(z)[0]
                est=predict(pred,z,UNIVERSE)[0]
                bank[k]=est
                t=kendalltau(est[:,1],acc).statistic
                summaries.append(dict(dataset=d,seed=seed,arm=k,
                    tau=t if np.isfinite(t) else 0,
                    mae=np.mean(abs(100*est[:,0]-acc)),fixed=acc[i0],random=perf,
                    selected=acc[est[:,1].argmax()],oracle=acc.max(),
                    policy_draw=probs[k]@acc,
                    cost_error=np.median(np.exp(abs(np.log(subset.fit.values)-est[:,2]))),
                    prob_move=.5*np.abs(probs[k]-probs['A']).sum()))
            offers={k:choose(g,pi) for k,pi in probs.items()}
            for name,(sampler,ranker) in combos.items():
                pool=offers[sampler]
                ids=pool[np.arange(len(pool)),np.argmax(bank[ranker][:,1][pool],axis=1)]
                top=acc[pool].max(1)
                scores=acc[ids]
                choices.append(dict(dataset=d,seed=seed,arm=name,generator=sampler,
                     predictor=ranker,mean=scores.mean(),sd=scores.std(ddof=1),
                     upper=top.mean(),miss=(top-scores).mean(),
                     exact=(abs(top-scores)<1.e-9).mean(),distinct=len(set(ids)),
                     charged=512,fit=np.mean(subset.fit.to_numpy()[ids])))
        print("scored",seed,flush=True)
    full=save('24/all_candidates',summaries)
    q=save('24/crossed',choices)
    f=full.groupby(['arm','dataset']).mean(numeric_only=True).reset_index()
    r=q.groupby(['arm','dataset']).mean(numeric_only=True).reset_index()
    df=save('24/grid_summary',f.groupby('arm').mean(numeric_only=True).drop(columns='seed').reset_index())
    dd=save('24/cross_summary',r.groupby('arm').mean(numeric_only=True).drop(columns='seed').reset_index())
    print(df.round(4).to_string(index=False),flush=True)
    print(dd.round(4).to_string(index=False),flush=True)
    cs=[]
    for frame,columns,comparisons in [
        (f,('mae','tau','selected','policy_draw'),[(x,'A') for x in 'BCDEFGH']),
        (r,('mean','upper','miss','exact'),[(x,'A') for x in
            ('B','C','D','E','F','G','H','DA','AD','UA','UD')]+
            [('D','AD'),('D','DA'),('D','UD'),('D','B'),('D','F'),('D','H'),('E','D')])]:
        for col in columns:
            a=frame.pivot(index='dataset',columns='arm',values=col)
            for left,right in comparisons:
                cs.append(dict(metric=col,left=left,right=right,**contrast(a[left],a[right])))
            if 'AD' in a:
                cs.append(dict(metric=col,left='D-AD',right='DA-A',
                          **contrast(a.D-a.AD,a.DA-a.A)))
    save('24/cross_tests',cs)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        evaluate()
