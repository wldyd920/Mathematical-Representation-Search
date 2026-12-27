"""A small, typed time-series expression language with learned five-tap filters.

Expressions here are numeric trees (no eval, no external executable input).
All functions preserve the [case, channel, time] axes and act within a case.
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.linalg import eigh
from scipy.fft import dct
from itertools import combinations

RAW = ('x',)
U = ('abs','root','energy','high','mean','diff','z','integral','center','contrast','cosine')
B = ('times','minus','plus','gate')


def node(op,*args):
    if op not in U+B or len(args)!=(1 if op in U else 2):
        raise ValueError(op)
    if op in ('times','plus'):
        args=tuple(sorted(args))
    if op=='abs' and args[0][0] in ('abs','energy'):
        return args[0]
    return (op,*args)


def text(tree):
    if tree==RAW:
        return 'x'
    return tree[0]+'('+','.join(map(text,tree[1:]))+')'


def restore(a):
    if a==['x'] or a==RAW:
        return RAW
    return node(a[0],*(restore(t) for t in a[1:]))


def stems():
    return [RAW]+[node(k,RAW) for k in ('z','diff','mean','high','integral','energy','cosine')]


def compose(seed=1414,n=24):
    rng=np.random.default_rng(seed)
    leaves=stems()+[node(k,RAW) for k in ('abs','root','contrast')]
    found=[]
    attempts=0
    def choose(seq):
        return seq[rng.integers(len(seq))]
    while len(found)<n:
        attempts+=1
        i=len(found)
        a,b=choose(leaves),choose(leaves)
        if a==b:
            continue
        if i%3==0:
            y=node(choose(B),a,b)
        elif i%3==1:
            y=node(choose(('energy','contrast','abs','root','z','high','diff')),a)
        else:
            y=node(choose(('abs','root','contrast','diff')),node(choose(B),a,b))
        if y not in leaves and y not in found:
            found.append(y)
        if attempts>10000:
            raise ValueError('requested too many distinct trees')
    return found,attempts


def project(x,c=8,w=256):
    x=np.asarray(x,float)
    if x.ndim!=3 or x.shape[2]<5:
        raise ValueError('3D signal with at least 5 time points is required')
    ix=np.linspace(0,x.shape[1]-1,min(c,x.shape[1]),dtype=int)
    it=np.linspace(0,x.shape[2]-1,min(w,x.shape[2]),dtype=int)
    # Preserve reduction order when a single case is replayed independently.
    return np.ascontiguousarray(x[:,ix][:,:,it])


def unit(x):
    u=x-x.mean(axis=-1,keepdims=True)
    return u/np.maximum(1e-8,np.sqrt(np.mean(u*u,axis=-1,keepdims=True)))


def lag_from(x):
    a=unit(x)
    threshold=max(1,min(20,(x.shape[-1]-1)//6))
    for lag in range(1,threshold+1):
        if np.mean(a[...,:-lag]*a[...,lag:])<.6:
            return lag
    return threshold


class Graph:
    def __init__(self,x,lag):
        self.memo={RAW:x}
        self.lag=int(lag)

    def run(self,t):
        if t in self.memo:
            return self.memo[t]
        op=t[0]
        a=self.run(t[1])
        lag=self.lag
        def smooth(v):
            return uniform_filter1d(v,size=2*lag+1,axis=-1,mode='reflect')
        if op=='z':
            u=unit(a)
        elif op=='center':
            u=a-a.mean(-1,keepdims=True)
        elif op=='integral':
            u=(a-a.mean(-1,keepdims=True)).cumsum(-1)/np.sqrt(a.shape[-1])
        elif op=='cosine':
            u=dct(a,axis=-1,norm='ortho')
        elif op=='diff':
            u=a-np.concatenate([np.repeat(a[...,:1],lag,axis=-1),a[...,:-lag]],axis=-1)
        elif op=='mean':
            u=smooth(a)
        elif op=='high':
            u=a-smooth(a)
        elif op=='energy':
            u=np.sqrt(np.maximum(0.,smooth(a*a)))
        elif op=='contrast':
            u=(a-smooth(a))/np.maximum(1.e-7,np.sqrt(np.maximum(0.,smooth(a*a))))
        elif op=='root':
            u=np.sign(a)*np.sqrt(np.abs(a))
        elif op=='abs':
            u=np.abs(a)
        elif op in B:
            b=self.run(t[2])
            if op=='times':
                u=a*b
            elif op=='minus':
                u=a-b
            elif op=='plus':
                u=a+b
            else:
                u=a*np.tanh(b)
        else:
            raise KeyError(op)
        if not np.isfinite(u).all():
            raise FloatingPointError(op)
        self.memo[t]=u
        return u


def delayed(x,d):
    x=np.ascontiguousarray(x)
    padded=np.pad(x,((0,0),(0,0),(2*d,2*d)),mode='reflect')
    views=np.lib.stride_tricks.sliding_window_view(padded,4*d+1,axis=2)[...,::d]
    return np.ascontiguousarray(views)


def summary_origin(signal):
    # A single direction for multiclass residuals. Fix its sign to make model
    # serialization invariant to the arbitrary orientation of eigenvectors.
    centered=signal-signal.mean(0)
    eig,q=eigh(centered.T@centered,check_finite=False)
    axis=q[:,-1]
    axis*=1 if axis[np.argmax(abs(axis))]>=0 else -1
    return centered@axis


def objective(Y,residual,mode,seed=1414):
    if mode=='random':
        return None
    r=summary_origin(Y if mode=='labels' else residual)
    if mode=='shuffle':
        r=np.random.default_rng(seed).permutation(r)
    return (r-r.mean())/max(r.std(),1.e-8)


def covariance(x):
    v=x-x.mean(2,keepdims=True)
    flat=v.reshape(len(v),-1,5)
    a=flat.transpose(0,2,1)@flat/flat.shape[1]
    # Per-case normalization makes the objective insensitive to a few high-energy rows.
    return a/np.maximum(1e-10,np.trace(a,axis1=1,axis2=2))[:,None,None]


def solve_filters(c,r,seed):
    if r is None:
        w=np.linalg.qr(np.random.default_rng(seed).normal(size=(5,2)))[0]
    else:
        S=(c*r[:,None,None]).mean(0)
        T=c.mean(0)
        G=T+(.02*np.trace(T)/5+1.e-8)*np.eye(5)
        values,basis=eigh(S,G,check_finite=False)
        w=basis[:,[0,-1]]
        if np.max(abs(S@w-(G@w)*values[[0,-1]]))>1.e-5:
            raise FloatingPointError('generalized eigenproblem')
    w=w/np.maximum(1.e-12,np.linalg.norm(w,axis=0))
    return w*np.where(w[np.argmax(np.abs(w),axis=0),np.arange(2)]<0,-1.,1.)


def pool(v,w):
    # A GEMM kernel may change reduction order with batch size. At zero a
    # different rounding changes the strict sign test, so use fixed ordering.
    f=v[...,0,None]*w[0]
    for j in range(1,5):
        f+=v[...,j,None]*w[j]
    rows=[]
    for res in (1,2,4):
        for block in np.array_split(f,res,axis=2):
            rows.extend([block.mean(2),block.std(2),np.log1p((block*block).mean(2)),
                         (block>0).mean(2),block.max(2),block.min(2)])
    a=np.stack(rows,axis=1).reshape(len(v),-1)
    if not np.isfinite(a).all():
        raise ValueError('invalid temporal feature')
    return a


@dataclass
class Filter:
    tree: tuple
    lag: int
    step: int
    weights: np.ndarray

    def transform(self,x):
        a=Graph(project(x),self.lag).run(self.tree)
        return pool(delayed(a,self.step),self.weights)

    def export(self):
        return dict(tree=self.tree,lag=int(self.lag),step=int(self.step),weights=self.weights.tolist())

    @classmethod
    def load(cls,s):
        w=np.asarray(s['weights'],float)
        if w.shape!=(5,2) or not np.isfinite(w).all():
            raise ValueError('weights')
        return cls(restore(s['tree']),int(s['lag']),int(s['step']),w)


def fit_filter(x,tree,step_id,r,seed=1414):
    u=project(x)
    lag=lag_from(u)
    step=step_scale(step_id,lag,u.shape[-1])
    z=delayed(Graph(u,lag).run(tree),step)
    return Filter(tree,lag,step,solve_filters(covariance(z),r,seed+step_id))


def step_scale(i,lag,length):
    return min([1,lag,2*lag,max(1,length//12)][i%4],max(1,(length-1)//4))


def checks():
    rng=np.random.default_rng(1400)
    x=rng.normal(size=(24,4,37))
    z=rng.normal(size=24)
    assert node('times',RAW,node('root',RAW))==node('times',node('root',RAW),RAW)
    assert node('abs',node('abs',RAW))==node('abs',RAW)
    trials,n=compose()
    assert len(set(trials))==len(trials)==24 and not set(trials)&set(stems())
    for j,a in enumerate(trials):
        op=fit_filter(x,a,j,z)
        again=Filter.load(json.loads(json.dumps(op.export())))
        assert op.tree==again.tree
        np.testing.assert_allclose(op.transform(x)[:1],again.transform(x[:1]),atol=1.e-9)
        assert op.transform(x).shape==(len(x),84*x.shape[1])
    print('checked',len(trials),'syntax, reload and batch invariance,',n,'draws')


if __name__=='__main__':
    checks()
