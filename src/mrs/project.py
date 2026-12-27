"""Fit the last ridge layer using *all* targets in a landmark feature space."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh,cho_factor,cho_solve
from circuits import ALPHA,solve


@dataclass
class LinearReadout:
    weight:np.ndarray
    bias:np.ndarray
    rank:int
    mse:float
    loo_hit:float

    def predict(self,cross):
        return cross@self.weight+self.bias


def full(K,Y,alpha=ALPHA):
    w=solve(K,Y,alpha)
    return LinearReadout(w,Y.mean(0),len(K),float('nan'),float('nan'))


def project(K,cross,Y,alpha=ALPHA,report=False):
    """K is m x m, cross is n x m. Kernel need not be centered."""
    if alpha<=0 or cross.shape!=(len(Y),len(K)) or K.shape!=(len(K),len(K)):
        raise ValueError('incompatible ridge inputs')
    mean=Y.mean(axis=0)
    w,U=eigh((K+K.T)*.5,check_finite=False)
    used=w>max(1.e-11,w[-1]*1.e-10)
    if not used.any():
        press=(Y-mean)*len(Y)/max(1,len(Y)-1)
        hit=((Y-press).argmax(1)==Y.argmax(1)).mean()
        return LinearReadout(np.zeros((len(K),Y.shape[1])),mean,0,
                             float(np.mean(np.sum(press**2,axis=1))),float(hit))
    V=U[:,used]/np.sqrt(w[used])
    F=cross@V
    mu=F.mean(axis=0)
    F-=mu
    gram=F.T@F
    gram.flat[::len(gram)+1]+=alpha
    Ch=cho_factor(gram,check_finite=False)
    beta=cho_solve(Ch,F.T@(Y-mean),check_finite=False)
    hit=loss=float('nan')
    if report:
        h=(F*cho_solve(Ch,F.T,check_finite=False).T).sum(1)+1/len(Y)
        err=(Y-mean-F@beta)/np.maximum(1.e-12,1.-h[:,None])
        loss=float(np.mean(np.sum(err*err,axis=1)))
        hit=float(((Y-err).argmax(1)==Y.argmax(1)).mean())
    return LinearReadout(V@beta,mean-mu@beta,len(beta),loss,hit)
