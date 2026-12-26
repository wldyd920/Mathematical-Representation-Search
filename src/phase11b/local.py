"""Fixed local maps. No validation scores or labels enter threshold selection."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from itertools import combinations
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline

FILTERS=np.full((9,84),-1,dtype=np.float32)
for j,positions in enumerate(combinations(range(9),3)):
    FILTERS[list(positions),j]=2


def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    return ((x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-8)).astype(np.float32)


def dilations(length):
    limit=max(1,length//16)
    return sorted(set(np.rint(np.geomspace(1,limit,num=5)).astype(int)))


def windows(x,d):
    return np.lib.stride_tricks.sliding_window_view(x,1+8*d,axis=1)[:,:,::d]


class Local:
    def __init__(self,mode):
        if mode not in ("single","multi","permuted","raw"):
            raise ValueError(mode)
        self.mode=mode

    def fit(self,x):
        if x.shape[1]<9:
            raise ValueError("Signal too short")
        rng=np.random.default_rng(371)
        self.order=np.arange(x.shape[1])
        if self.mode=="permuted":
            self.order=np.random.default_rng(2001).permutation(self.order)
        self.cuts={}
        if self.mode=="raw":
            return self
        z=normalize(x)[:,self.order]
        ds=dilations(z.shape[1])
        q=3
        if self.mode=="single":
            q=3*len(ds)
            ds=[1]
        for d in ds:
            w=windows(z,d)
            n,t,_=w.shape
            # Same pooled training positions for all filters, bounded working set.
            ix=rng.choice(n*t,min(n*t,4096),replace=False)
            values=w[ix//t,ix%t,:]@FILTERS
            self.cuts[d]=np.quantile(values,np.arange(1,q+1)/(q+1),axis=0).astype(np.float32)
        return self

    def transform(self,x):
        z=normalize(x)[:,self.order]
        if self.mode=="raw":
            return z
        blocks=[]
        for d,thresholds in self.cuts.items():
            w=windows(z,d)
            chunk=max(1,16384//w.shape[1])
            rows=[]
            for j in range(0,len(z),chunk):
                values=np.ascontiguousarray(w[j:j+chunk])@FILTERS
                rows.append(np.hstack([(values>h).mean(axis=1,dtype=np.float32) for h in thresholds]))
            blocks.append(np.vstack(rows))
        return np.hstack(blocks)


def fit_score(x,y,v,method):
    local=Local(method).fit(x)
    a=local.transform(x)
    b=local.transform(v)
    estimator=make_pipeline(StandardScaler(),RidgeClassifier(alpha=.1*len(y),solver="cholesky"))
    return estimator.fit(a,y).predict(b),a.shape[1]
