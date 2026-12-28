"""Paired contrasts on independent task/source units. Fractions in memory."""
import numpy as np
from scipy.stats import binomtest


def contrast(a,b,seed=2229,reps=10000,coverage=.95):
    d=np.asarray(a,dtype='f8')-np.asarray(b,dtype='f8')
    assert d.ndim==1 and np.isfinite(d).all()
    rng=np.random.default_rng(seed)
    distrib=d[rng.integers(len(d),size=(reps,len(d)))].mean(axis=1)
    lo,hi=np.quantile(distrib,[(1-coverage)/2,(1+coverage)/2])
    w=int(np.sum(d>1.e-9))
    l=int(np.sum(d< -1.e-9))
    p=binomtest(w,w+l,.5).pvalue if w+l else 1.
    omit=(d.sum()-d)/max(1,len(d)-1)
    return dict(n=len(d),mean=d.mean(),lo=lo,hi=hi,coverage=coverage,
                wins=w,ties=len(d)-w-l,losses=l,sign_p=p,
                leave_one_min=omit.min(),leave_one_max=omit.max())
