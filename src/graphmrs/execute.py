"""Adapt a concrete generated program to labeled time-series data.

One program uses a bounded fitted feature bank and an independently fitted classifier.
Optimization labels enter only through fit. Predict never receives validation labels.
"""
import sys
import time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from shared import ROOT
from programs import VIEWS,MAPS,HEADS,Program
sys.path.insert(0,str(ROOT/"src/mrs"))
from signals import Signals, Budget


def line(n,k):
    return np.linspace(0,n-1,min(n,k)).astype(int)


def compact(x,max_c=24,max_t=512):
    x=np.asarray(x,dtype='f4')
    if x.ndim==2:
        x=x[:,None,:]
    if x.ndim!=3 or min(x.shape)<1:
        raise ValueError("expected N x C x T")
    x=x[:,line(x.shape[1],max_c)][:,:,line(x.shape[2],max_t)]
    if x.shape[-1]<20:
        x=x[:,:,np.linspace(0,x.shape[-1]-1,20).round().astype(int)]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite, impute per series before fit")
    return np.ascontiguousarray(x,dtype='f4')


def zscore(x):
    return (x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1.e-6)


def view(x,v):
    if v==0:
        return x
    if v==1:
        return zscore(x)
    if v==2:
        return np.diff(x,axis=-1)
    if v==3:
        return np.log1p(np.abs(np.fft.rfft(x,axis=-1))/np.sqrt(x.shape[-1])).astype('f4')
    raise ValueError(v)


def measure(z,m,conv=None):
    n,c,t=z.shape
    if m==0:
        return z[:,:,line(t,96)].reshape(n,-1)
    if m==1:
        out=[]
        for k in (1,2,4):
            for a in np.array_split(z,k,axis=-1):
                out.extend([a.mean(-1),a.std(-1),a.min(-1),a.max(-1),a[:,:,-1]-a[:,:,0]])
        return np.hstack(out)
    if m==2:
        # Batched float32 GEMM can change the nearly constant lag-0 diagonal
        # with batch size. Center, accumulate in a fixed order, then round once.
        r=zscore(np.ascontiguousarray(z,dtype=np.float64))
        out=[z.mean(-1),z.std(-1),z.min(-1),z.max(-1),np.abs(np.diff(z)).mean(-1)]
        for d in (0,1,2,4,8,16,32):
            if d*2>=t:
                break
            q=(np.einsum('nct,ndt->ncd',r[:,:,:t-d],r[:,:,d:],
                         dtype=np.float64,optimize=False)/(t-d)).astype('f4')
            out.extend([np.diagonal(q,axis1=1,axis2=2),q.reshape(n,-1)])
        return np.hstack(out)
    if m==3:
        f=conv.transform(z,('R','H'))
        return np.hstack([f['R'],f['H']]).astype('f4')
    raise ValueError(m)


def fit_view(z,m,full=False):
    if m!=3:
        return None
    b=Budget(width=512,dilations=5,filters=42,cuts=3,groups=8,seed=2211) if full else (
        Budget(width=256,dilations=3,filters=18,cuts=2,groups=4,seed=2211))
    return Signals(b).fit(z[:min(len(z),1024)])


def warm():
    z=np.random.default_rng(2200).normal(size=(8,2,20)).astype('f4')
    measure(z,3,fit_view(z,3))


class Block:
    def __init__(self,key,full=False):
        self.v,self.m=divmod(key,4)
        self.full=full
    def fit(self,z):
        self.conv=fit_view(z,self.m,self.full)
        f=measure(z,self.m,self.conv)
        self.mean=f.mean(0,dtype='f8').astype('f4')
        self.scale=np.maximum(f.std(0,dtype='f8').astype('f4'),1.e-6)
        if not np.isfinite(self.scale).all():
            raise ArithmeticError('block scaling')
        return self.standardize(f)
    def standardize(self,f):
        return np.clip((f-self.mean)/self.scale,-7.,7.).astype('f4',copy=False)
    def apply(self,z):
        return self.standardize(measure(z,self.m,self.conv))


def assemble(fs,join,head,full):
    # Deterministic column budget. Neither query nor outcome changes selected columns.
    cap=((1536,1536,768,256) if full else (512,512,256,96))[head]
    xs=[a[:,line(a.shape[1],cap)] for a in fs]
    if join==2:
        w=min(128,*(a.shape[1] for a in xs))
        xs.append(xs[0][:,line(xs[0].shape[1],w)]*xs[1][:,line(xs[1].shape[1],w)])
    if head<=1:
        xs=[z/np.sqrt(max(1,z.shape[1])) for z in xs]
    return np.ascontiguousarray(np.hstack(xs),dtype='f4')


def learner(h,nclasses,full,seed):
    if h in (0,1):
        return SVC(kernel='linear' if h==0 else 'rbf',gamma='scale',C=6,
                   cache_size=110,random_state=seed)
    if h==2:
        return ExtraTreesClassifier(n_estimators=300 if full else 48,random_state=seed,
                                    n_jobs=1,max_features='sqrt')
    if h==3:
        return CatBoostClassifier(iterations=220 if full else 32,depth=6 if full else 4,
                     border_count=64 if full else 24,random_seed=seed,learning_rate=.11,
                     verbose=False,allow_writing_files=False,thread_count=1)
    raise ValueError(h)


def predict_labels(m,x):
    return np.asarray(m.predict(x,thread_count=1) if isinstance(m,CatBoostClassifier)
                      else m.predict(x)).reshape(-1).astype(int)


class Candidate:
    """Compiled instruction specialization. Views are computed once and fanned out."""
    def __init__(self,p,full=False,seed=2211):
        self.p,self.full,self.seed=p,full,seed

    def fit(self,x,y):
        self.blocks={}
        fs=[]
        vs={}
        for a in self.p.paths:
            key=a//4
            if key not in vs:
                vs[key]=view(x,key)
            block=Block(a,self.full)
            fs.append(block.fit(vs[key]))
            self.blocks[a]=block
        f=assemble(fs,self.p.join,self.p.head,self.full)
        self.classifier=learner(self.p.head,len(set(y)),self.full,self.seed)
        self.classifier.fit(f,y)
        self.feature_bytes=f.nbytes
        return self

    def transform(self,x):
        vs={}
        fs=[]
        for a in self.p.paths:
            k=a//4
            if k not in vs:
                vs[k]=view(x,k)
            fs.append(self.blocks[a].apply(vs[k]))
        return assemble(fs,self.p.join,self.p.head,self.full)

    def predict(self,x):
        return predict_labels(self.classifier,self.transform(x))


class TrialBank:
    """Cache transforms across candidates, never classifiers, labels or reported outcomes."""
    def __init__(self,x,y,q,seed=2211):
        self.x,self.y,self.q=x,y,q
        self.views,self.blocks={},{}
        self.seed=seed

    def block(self,i):
        v=i//4
        if v not in self.views:
            t=time.perf_counter()
            z=view(self.x,v)
            elapsed=time.perf_counter()-t
            self.views[v]=(z,view(self.q,v),elapsed)
        if i not in self.blocks:
            z,query,_=self.views[v]
            t=time.perf_counter()
            b=Block(i)
            a=b.fit(z)
            elapsed=time.perf_counter()-t
            self.blocks[i]=(a,b.apply(query),elapsed)
        return self.blocks[i]

    def fit_one(self,p):
        t0=time.perf_counter()
        banks=[self.block(a) for a in p.paths]
        inherited=sum(b[2] for b in banks)+sum(self.views[v][2] for v in {i//4 for i in p.paths})
        t=time.perf_counter()
        f=assemble([b[0] for b in banks],p.join,p.head,False)
        model=learner(p.head,len(set(self.y)),False,self.seed)
        model.fit(f,self.y)
        fit=time.perf_counter()-t+inherited
        out=predict_labels(model,assemble([b[1] for b in banks],p.join,p.head,False))
        return out,dict(fit=fit,elapsed=time.perf_counter()-t0,feature_bytes=f.nbytes)
