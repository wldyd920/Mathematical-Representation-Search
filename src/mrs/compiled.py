"""Compile a weighted linear or linear + radial feature kernel into inference coefficients."""
from dataclasses import dataclass
import numpy as np
from circuits import Features,Kernel,mix,rbf
from frequency import spectrum
from signals import safe


def block(state,x,k):
    return spectrum(x) if k=='C' else state.transform(x,[k])[k]


def batches(n,batch):
    for first in range(0,n,batch):
        yield slice(first,min(n,first+batch))


@dataclass
class Layer:
    mean:np.ndarray
    scale:np.ndarray
    shift:np.ndarray
    overall:float
    coef:np.ndarray
    centers:np.ndarray=None
    gram_weights:np.ndarray=None
    radial_bias:np.ndarray=None

    def apply(self,v):
        A=(np.clip((v-self.mean)/self.scale,-8.,8.)-self.shift)/self.overall
        out=A@self.coef
        if self.centers is not None:
            K=A@self.centers.T
            R=radial(K,np.sum(A*A,axis=1),np.sum(self.centers**2,axis=1))
            out+=R@self.gram_weights+self.radial_bias
        return out

    def arrays(self):
        return {k:np.asarray(v) for k,v in vars(self).items() if v is not None}

    @classmethod
    def load(cls,data):
        return cls(**{k:v if k!='overall' else float(v) for k,v in data.items()})


def radial(A,q,p):
    return np.exp(-.5*np.maximum(0.,q[:,None]+p-2*A))


def map_joint(K,V,q):
    """Combine centered linear and RBF similarities without any query-to-query products."""
    d=K.diagonal()
    R=radial(K,d,d)
    mu=R.mean(0)
    norm=float(R.diagonal().mean()-mu.mean())
    if norm<=1.e-12:
        return K*.5,V*.5
    out=(K+(R-mu-mu[:,None]+mu.mean())/norm)*.5
    L=radial(V,q,d)
    cross=(V+(L-mu-L.mean(1,keepdims=True)+mu.mean())/norm)*.5
    return (out+out.T)*.5,cross


def compile_layer(f,w,nonlinear=False):
    # Absorb a kernel's learned coefficient vector into feature weights.
    # For nonlinear inference, transfer both the column mean and the row mean.
    kwargs={}
    if nonlinear:
        w=.5*w
        K=f.train@f.train.T
        r=radial(K,K.diagonal(),K.diagonal())
        a=r.mean(0)
        norm=float(r.diagonal().mean()-a.mean())
        if norm>1.e-12:
            kwargs=dict(centers=f.train,gram_weights=(w-w.mean(0))/norm,
                        radial_bias=(a.mean()-a)@w/norm)
    return Layer(f.center,f.scale,f.shift,f.overall,f.train.T@w,**kwargs)


def train_block(state,centers,k,nonlinear):
    f=Features.fit(block(state,centers,k))
    K=f.train@f.train.T
    if nonlinear:
        # Centering is evaluated with the landmark distribution only.
        G,_=map_joint(K,np.empty((0,len(K))),np.empty(0))
    else:
        G=K
    return f,Kernel(G,G[:0])


def extend(state,k,f,raw,batch,nonlinear):
    """Cross-kernel rows. Centering always uses fitted landmark statistics."""
    out=np.empty((len(raw),len(f.train)))
    if nonlinear:
        B=f.train@f.train.T
        p=B.diagonal()
        R=radial(B,p,p)
        a=R.mean(0)
        norm=float(R.diagonal().mean()-a.mean())
    for sl in batches(len(raw),batch):
        G=f.apply(block(state,raw[sl],k))
        V=G@f.train.T
        if nonlinear:
            if norm>1.e-12:
                r=radial(V,np.sum(G**2,axis=1),p)
                V+=(r-r.mean(1,keepdims=True)-a+a.mean())/norm
            V*=.5
        out[sl]=V
    return out
