"""Kernel programs for stage 15. A train/cross pair never needs test/test similarities."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from signals import FAMILIES

BASE=('mix','R','H','Q','X')
TWO=('mix','R','H')
ALPHA=.15


def inverse(a,amount):
    if amount<=0:
        raise ValueError('positive ridge required')
    b=a.copy()
    b.flat[::len(b)+1]+=amount
    return cho_solve(cho_factor(b,check_finite=False),np.eye(len(a)),check_finite=False)


def solve(K,Y,alpha=ALPHA):
    b=K.copy()
    b.flat[::len(b)+1]+=alpha
    return cho_solve(cho_factor(b,check_finite=False),Y-Y.mean(0),check_finite=False)


@dataclass
class Kernel:
    k:np.ndarray
    l:np.ndarray

    def center(self):
        a=self.k.mean(0)
        x=self.k-a-a[:,None]+a.mean()
        y=self.l-a-self.l.mean(1,keepdims=True)+a.mean()
        norm=np.trace(x)/len(x)
        if norm<=1.e-12:
            return Kernel(np.zeros_like(x),np.zeros_like(y))
        return Kernel((x+x.T)/2/norm,y/norm)

    def predict(self,Y,alpha=ALPHA):
        return self.l@solve(self.k,Y,alpha)+Y.mean(0)


def mix(items,weights=None):
    if weights is None:
        weights=np.ones(len(items))
    if min(weights)<0 or sum(weights)<=0 or len(weights)!=len(items):
        raise ValueError('invalid branch weights')
    weights=np.asarray(weights)/sum(weights)
    return Kernel(sum(v*g.k for g,v in zip(items,weights)),sum(v*g.l for g,v in zip(items,weights)))


def interacted(a,b):
    # The tensor product retains a linear path for nearly orthogonal pairs.
    c=Kernel(a.k*b.k,a.l*b.l).center()
    return mix([a,b,c],[.3,.3,.4])


def innovation(a,b):
    # The first features predict and subtract the second features on the fit rows.
    # Solve P once. Extension for a test case is b_* - a_* A_reg^{-1} B.
    precision=inverse(a.k,.5)
    P=.5*precision
    c=Kernel(P@b.k@P.T,(b.l-a.l@precision@b.k)@P.T).center()
    return mix([a,c])


def rbf(a,d,e,bw=1.):
    def apply(matrix,norm):
        return np.exp(-np.maximum(0,norm[:,None]+d-2*matrix)/(2*bw))
    return Kernel(apply(a.k,d),apply(a.l,e)).center()


@dataclass
class Features:
    center:np.ndarray
    scale:np.ndarray
    shift:np.ndarray
    overall:float
    train:np.ndarray

    @classmethod
    def fit(cls,u):
        mu=u.mean(0)
        sd=u.std(0)
        # A soft floor damps almost-constant channels without scaling up noise.
        s=sd[sd>1.e-10]
        floor=max(1.e-8,.02*np.median(s)) if len(s) else 1.
        std=np.sqrt(sd**2+floor**2)
        a=np.clip((u-mu)/std,-8.,8.)
        shift=a.mean(0)
        a-=shift
        scale=max(1.e-6,np.sqrt(np.sum(a*a)/len(a)))
        return cls(mu,std,shift,float(scale),np.ascontiguousarray(a/scale))

    def apply(self,v):
        return (np.clip((v-self.center)/self.scale,-8.,8.)-self.shift)/self.overall

    def gram(self,v):
        return Kernel(self.train@self.train.T,self.apply(v)@self.train.T)


def banks(a,b):
    return {k:Features.fit(a[k]).gram(b[k]) for k in a}


def evaluate(tree,bank,memo=None):
    if isinstance(tree,str):
        return bank[tree]
    if memo is None:
        memo={}
    if tree in memo:
        return memo[tree]
    op=tree[0]
    if op=='weight':
        z=mix([bank[k] for k in tree[2:]],tree[1])
    else:
        ch=[evaluate(x,bank,memo) for x in tree[1:]]
        if op=='mix':
            z=mix(ch)
        elif op=='times':
            z=interacted(*ch)
        elif op=='next':
            z=innovation(*ch)
        else:
            raise ValueError('unknown structural primitive')
    memo[tree]=z
    return z


def as_tuple(a):
    return tuple(map(as_tuple,a)) if isinstance(a,(list,tuple)) else a


def formula(t):
    if isinstance(t,str):
        return t
    if t[0]=='weight':
        return 'sum('+','.join(f'{v:.4f}*{key}' for v,key in zip(t[1],t[2:]))+')'
    return t[0]+'('+','.join(map(formula,t[1:]))+')'


def loo(K,Y,alpha=ALPHA):
    # Analytic leave-one-out residual of a fixed, centered feature matrix, intercept retained.
    n=len(K)
    A=inverse(K,alpha)
    inv=A.diagonal()-1/(n*alpha)
    if np.min(inv)<=0:
        raise ArithmeticError('no independent deletion target')
    return (A@(Y-Y.mean(0)))/inv[:,None]


def order(bank,Y):
    e=[loo(bank[k].k,Y).reshape(-1) for k in FAMILIES]
    candidates=list(range(len(e)))
    residual=0.
    picks=[]
    while candidates:
        j=min(candidates,key=lambda i:float(np.mean((residual+e[i])**2)))
        residual=residual+e[j]
        candidates.remove(j)
        picks.append(FAMILIES[j])
    return tuple(picks)


def structures(leaves):
    # Exactly four paths per program. Each nonbase graph uses at most two
    # conditional branches. The same shape list is reused by the random control.
    a,b,c,d=leaves
    m=lambda *x:('mix',*x)
    f=lambda x,y:('next',x,y)
    g=lambda x,y:('times',x,y)
    return [BASE,m(f(a,b),f(c,d)),m(g(a,b),g(c,d)),
            f(m(a,b),m(c,d)),g(m(a,b),m(c,d)),
            m(f(a,c),g(b,d)),m(g(a,c),f(b,d)),
            f(a,g(m(b,c),d)),g(a,f(m(b,d),c))]


def weights(leaves):
    props=[(4,1,1,1),(4,4,1,1),(4,3,2,1),(3,1,3,1),(2,2,2,1),
           (3,1,1,3),(6,2,1,1),(1,2,2,2)]
    return [BASE]+[('weight',w,*leaves) for w in props]


def objective(p,Y):
    return float(((p-Y)**2).sum(1).mean()+.5*(p.argmax(1)!=Y.argmax(1)).mean())


def plans(bank,Y):
    a=order(bank,Y)
    rng=np.random.default_rng(1501)
    other=tuple(rng.permutation(list(FAMILIES)).tolist())
    return a,{'designed':structures(a),'random':structures(other),'weights':weights(a)}


def screen(programs,bank,Y,T):
    rows=[]
    for j,tree in enumerate(programs):
        p=evaluate(tree,bank).predict(Y)
        rows.append((objective(p,T),j,tree))
    return min(rows)[2],rows


def leaves(tree):
    if isinstance(tree,str):
        return [tree]
    if tree[0]=='weight':
        return list(tree[2:])
    return sum([leaves(t) for t in tree[1:]],[])
