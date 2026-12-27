"""An analytic readout of a constant-correlation error surrogate.

The costs below begin after each candidate's deletion residuals are available.
This cannot replace the cost of evaluating the candidates themselves.
"""
import numpy as np
from circuits import loo,ALPHA


def subset(y,budget=48,seed=1701):
    """Stratified sample, preserve at least one observation from each class."""
    rng=np.random.default_rng(seed)
    classes,inv,count=np.unique(y,return_inverse=True,return_counts=True)
    n=len(y)
    m=min(n,max(budget,len(classes)))
    if m==n:
        return np.arange(n)
    a=(count-1)*(m-len(count))/(n-len(count))
    use=1+np.floor(a).astype(int)
    remain=m-use.sum()
    extra=np.argsort(-(a-np.floor(a)),kind='stable')[:remain]
    use[extra]+=1
    ix=rng.permutation(np.concatenate([rng.choice(np.flatnonzero(inv==j),amount,replace=False)
                                       for j,amount in enumerate(use)]))
    assert len(ix)==len(set(ix))==m and np.all(use<=count)
    return ix


def describe_errors(errors):
    p,n=errors.shape[:2]
    x=errors.reshape(p,-1)
    norm=np.linalg.norm(x,axis=1)
    z=(x/np.maximum(norm,1.e-14)[:,None]).sum(0)
    if p<=1:
        rho=0.
    else:
        rho=np.clip((z@z-p)/(p*(p-1)),-1/(p-1),1.)
    return norm/np.sqrt(n),float(rho)


def from_risks(s,rho,shrink=.06):
    """Simplex optimum for a diagonal plus rank-one surrogate via a sorted prefix."""
    s=np.asarray(s,dtype=float)
    if s.ndim!=1 or not len(s) or not np.isfinite(s).all() or np.min(s)<0:
        raise ValueError('invalid risk vector')
    if not np.isfinite(rho) or rho>1. or rho*(len(s)-1)<-1.0000001 or shrink<=0:
        raise ValueError('non-positive correlation surrogate')
    zero=s<=1.e-12
    if zero.any():
        return zero/zero.sum()
    inverse=s.min()/s
    ordered=np.sort(inverse)[::-1]
    cutoff=rho*np.cumsum(ordered)/(1.-rho+shrink+rho*np.arange(1,len(s)+1))
    k=np.flatnonzero(ordered>cutoff)[-1]
    a=inverse*np.maximum(0.,inverse-cutoff[k])
    return a/a.sum()


def screen_errors(bank,Y,alpha=ALPHA):
    return np.stack([loo(k.k,Y,alpha) for k in bank.values()])


def route(errors,rho=None,maximum=None):
    s,r=describe_errors(errors)
    if rho is None:
        rho=r
    w=from_risks(s,rho)
    if maximum is not None and maximum<len(w):
        w[np.argsort(-w,kind='stable')[maximum:]]=0.
        w/=w.sum()
    return w
