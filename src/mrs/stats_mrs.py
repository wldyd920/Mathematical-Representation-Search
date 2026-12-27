"""Paired task summaries; sources, not splits, are the sampling unit."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def interval(x,seed=1209,reps=10000,stat='mean'):
    a = np.asarray(x,float).ravel()
    if len(a)==0 or not np.isfinite(a).all():
        raise ValueError('empty/nonfinite interval input')
    rng = np.random.default_rng(seed)
    boot = rng.choice(a,(reps,len(a)))
    val = np.median(boot,axis=1) if stat=='median' else boot.mean(1)
    return np.quantile(val,[.025,.975])


def contrast(df,left,right,how='difference',group='group'):
    a,b = df[left].to_numpy(float),df[right].to_numpy(float)
    u = a/b if how=='ratio' else a-b
    eq = 1 if how=='ratio' else 0
    values = pd.DataFrame(dict(d=df.dataset,g=df[group],v=u)).groupby(['d','g']).v.mean()
    grouped = values.groupby('g').mean()
    obs = grouped.values
    lo,hi = interval(obs)
    npos = int((obs>eq+1e-9).sum())
    nneg = int((obs<eq-1e-9).sum())
    n = npos+nneg
    p = binomtest(npos,n,p=.5).pvalue if n else 1.
    return dict(left=left,right=right,datasets=len(values),groups=len(obs),
                task_mean=values.mean(),group_mean=obs.mean(),low=lo,high=hi,
                group_wins=npos,group_ties=len(obs)-n,group_losses=nneg,sign_p=p,
                task_wins=int((values>eq+1e-9).sum()),task_ties=int((abs(values-eq)<1e-9).sum()),
                task_losses=int((values<eq-1e-9).sum()))


def holm(ps):
    order = np.argsort(ps)
    a = np.empty(len(ps))
    a[order] = np.minimum(1,np.maximum.accumulate(np.asarray(ps)[order]*np.arange(len(ps),0,-1)))
    return a


def cvfolds(groups,k=5):
    from sklearn.model_selection import GroupKFold
    for i,(train,test) in enumerate(GroupKFold(k).split(groups,groups=groups)):
        assert not set(groups[train]) & set(groups[test])
        yield i,train,test
