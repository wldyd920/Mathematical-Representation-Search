"""Estimate nonnegative mixtures of branch scores using fixed-design LOO errors."""
from itertools import combinations
import numpy as np
from circuits import ALPHA,FAMILIES,order,structures,mix,loo,evaluate,objective,formula


def simplex(C,shrink=.06):
    """Active-set enumeration of min w'Mw on the unit simplex for a small bank."""
    if not 1<=len(C)<=10 or shrink<0 or not np.isfinite(C).all():
        raise ValueError('invalid Gram or shrinkage')
    M=C+shrink*np.diag(np.diag(C))+1.e-12*np.eye(len(C))
    best=np.inf
    for k in range(1,len(C)+1):
        for active in combinations(range(len(C)),k):
            z=np.linalg.solve(M[np.ix_(active,active)],np.ones(k))
            if z.min()<-1.e-9:
                continue
            w=np.zeros(len(C))
            w[list(active)]=np.maximum(0,z)/np.maximum(z,0).sum()
            risk=float(w@M@w)
            if risk<best:
                weights,best=w,risk
    assert np.min(M@weights-best)>=-1.e-7*max(1.,abs(best))
    return weights


def errors(bank,Y,alpha=ALPHA):
    error=np.stack([loo(bank[k].k,Y,alpha) for k in bank])
    vec=error.reshape(len(bank),-1)
    cov=vec@vec.T/len(Y)
    acc=np.mean((Y[None]-error).argmax(-1)==Y.argmax(-1)[None],axis=1)
    return cov,error,acc


def weights(bank,Y,alpha=ALPHA,shrink=.06):
    return simplex(errors(bank,Y,alpha)[0],shrink)


def adaptive_graph(bank,Y,alpha=ALPHA):
    seq=order(bank,Y)
    loss=[]
    for j,t in enumerate(structures(seq)):
        model=evaluate(t,bank)
        e=loo(model.k,Y,alpha)
        loss.append((objective(Y-e,Y),j,t))
    return min(loss)[2]
