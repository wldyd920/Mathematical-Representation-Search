"""Four time-series views. Learned thresholds see only the fit rows.

The kernels, grouping, scaling and pooling budgets are our own. These classes
are not drop-in reproductions of MiniRocket, MultiRocket, HYDRA or QUANT.
"""
from dataclasses import dataclass, asdict
from itertools import combinations
import numpy as np
from numba import njit

FAMILIES=('R','H','Q','X')


@dataclass(frozen=True)
class Budget:
    width:int=512
    dilations:int=5
    filters:int=42
    cuts:int=3
    groups:int=8
    projections:int=16
    channels:int=8
    depth:int=3
    seed:int=1501


def line(n,m):
    return np.linspace(0,n-1,min(n,m),dtype=int)


def safe(a):
    if not np.isfinite(a).all():
        raise ValueError('nonfinite signal')
    return np.ascontiguousarray(a,dtype=np.float64)


def normalized(a):
    x=a-a.mean(-1,keepdims=True)
    return x/np.maximum(x.std(-1,keepdims=True),1.e-8)


def input_array(a):
    x=np.asarray(a,dtype=np.float64)
    if x.ndim==2:
        x=x[:,None,:]
    if x.ndim!=3 or min(x.shape)<1 or x.shape[2]<10:
        raise ValueError('expected nonempty [n,channel,time>=10]')
    return safe(x)


def _project(x,W):
    # Fixed channel reduction order independent of batch size.
    if W.shape==(1,1):
        return np.ascontiguousarray(x,dtype=np.float32)
    out=np.empty((len(x),len(W),x.shape[-1]),dtype=np.float32)
    for j,row in enumerate(W):
        active=np.flatnonzero(row)
        z=x[:,active[0]]*row[active[0]]
        for k in active[1:]:
            z+=x[:,k]*row[k]
        out[:,j]=z
    return out


def projections(c,count,rng):
    if c==1:
        return np.ones((1,1))
    m=max(min(count,2*c+4),min(c,count))
    P=np.zeros((m,c))
    for i,j in enumerate(line(c,(m+1)//2)):
        P[i,j]=1.
    for row in P:
        if not row.any():
            size=int(rng.integers(2,min(8,c)+1))
            ix=rng.choice(c,size,replace=False)
            row[ix]=rng.choice([-1.,1.],size) if rng.random()<.5 else 1.
            row/=np.sqrt(size)
    return P


def view(x,P,diff,local):
    x=np.diff(x,axis=2) if diff else x
    if local:
        x=normalized(x)
    return _project(x,P)


@njit(cache=True,inline='always')
def _value(x,w,j,d):
    if j>=4*d and j+4*d<len(x):
        return (w[0]*x[j-4*d]+w[1]*x[j-3*d]+w[2]*x[j-2*d]+w[3]*x[j-d]+w[4]*x[j]+
                w[5]*x[j+d]+w[6]*x[j+2*d]+w[7]*x[j+3*d]+w[8]*x[j+4*d])
    value=np.float32(0.)
    for k in range(9):
        i=j+(k-4)*d
        if i>=0 and i<len(x):
            value+=w[k]*x[i]
    return value


@njit(cache=True,nogil=True)
def _thresholds(X,weights,dils,proj,samples,q):
    T=X.shape[2]
    out=np.zeros(q.shape,dtype=np.float32)
    for i in range(len(dils)):
        d=dils[i]
        edge=0 if i%2==0 or 8*d>=T else 4*d
        vals=np.empty(T-2*edge,dtype=np.float32)
        x=X[samples[i],proj[i]]
        for j in range(edge,T-edge):
            vals[j-edge]=_value(x,weights[i],j,d)
        vals.sort()
        for k in range(q.shape[1]):
            s=q[i,k]*(len(vals)-1)
            a=int(s)
            out[i,k]=vals[a]+(s-a)*(vals[min(a+1,len(vals)-1)]-vals[a])
    return out


@njit(cache=True,nogil=True)
def _regions(X,weights,dils,proj,cuts):
    T=X.shape[2]
    nc=cuts.shape[1]
    out=np.zeros((len(X),len(dils)*nc*4),dtype=np.float32)
    z=np.empty(T,dtype=np.float32)
    for n in range(len(X)):
        for i in range(len(dils)):
            d=dils[i]
            x=X[n,proj[i]]
            edge=0 if i%2==0 or 8*d>=T else 4*d
            L=T-2*edge
            for j in range(L):
                z[j]=_value(x,weights[i],j+edge,d)
            for k in range(nc):
                off=(i*nc+k)*4
                a=cuts[i,k]
                num=0
                run=0
                longest=0
                moment=0.
                excess=0.
                for j in range(L):
                    if z[j]>a:
                        num+=1
                        run+=1
                        moment+=j+.5
                        excess+=z[j]-a
                    else:
                        if run>longest:
                            longest=run
                        run=0
                out[n,off]=num/L
                out[n,off+1]=max(longest,run)/L
                out[n,off+2]=np.log1p(excess/max(1,num))
                out[n,off+3]=moment/(L*max(1,num))
    return out


@njit(cache=True,nogil=True)
def _matches(X,w,dils,proj):
    T=X.shape[2]
    size=w.shape[1]
    out=np.zeros((len(X),len(dils)*4*size),dtype=np.float32)
    for n in range(len(X)):
        for i in range(len(dils)):
            d=dils[i]
            x=X[n,proj[i]]
            for j in range(T):
                off=(2*i+int(2*j>=T))*2*size
                big=small=_value(x,w[i,0],j,d)
                u=v=0
                for k in range(1,size):
                    t=_value(x,w[i,k],j,d)
                    if t>big:
                        u=k
                        big=t
                    if t<small:
                        v=k
                        small=t
                if big>0:
                    out[n,off+u]+=big
                out[n,off+size+v]+=1
    return np.sqrt(out)


def dilation_grid(t,k):
    return np.unique(np.geomspace(1,max(1,(t-1)//8),k).round().astype(np.int64))


def _bank(x,P,budget,diff,rng):
    a=view(x,P,diff,False)
    grid=dilation_grid(a.shape[-1],budget.dilations)
    inds=np.array(list(combinations(range(9),3)))
    count=min(len(inds),budget.filters)
    W=-np.ones((len(grid)*count,9),dtype=np.float32)
    pick=np.vstack([rng.permutation(inds)[:count] for _ in grid])
    W[np.arange(len(W))[:,None],pick]=2.
    W/=np.float32(np.sqrt(18))
    d=np.repeat(grid,count)
    m=rng.integers(0,len(P),len(d),dtype=np.int64)
    q=(np.arange(1,len(d)*budget.cuts+1)*((np.sqrt(5)+1)/2.)%1).reshape(len(d),-1)
    s=rng.integers(0,len(a),len(d),dtype=np.int64)
    cuts=_thresholds(a,W,d,m,s,q)
    gd=np.repeat(grid,budget.groups)
    H=rng.standard_normal((len(gd),8,9))
    H-=H.mean(2,keepdims=True)
    H/=abs(H).sum(2,keepdims=True)
    gp=rng.integers(0,len(P),len(gd),dtype=np.int64)
    return (W,d,m,cuts),(H.astype(np.float32),gd,gp)


def _intervals(n,depth):
    seen=set()
    for level in range(depth+1):
        pieces=2**level
        if pieces>n:
            break
        for offset in ([0] if level==0 else [0,.5]):
            for j in range(pieces-int(offset>0)):
                a=int(n*(j+offset)/pieces)
                b=int(n*(j+1+offset)/pieces)
                if (a,b) not in seen and a<b:
                    yield a,b
                    seen.add((a,b))


def _distribution(x,b):
    nx=x.shape[-1]
    z=np.diff(x,axis=-1)
    e=np.log1p(np.abs(np.fft.rfft(x,axis=-1))/np.sqrt(nx))
    result=[]
    for y in [x,z,np.diff(z,axis=-1),e]:
        for a,c in _intervals(y.shape[-1],b.depth):
            w=y[...,a:c]
            l=c-a
            ix=np.rint(np.linspace(0,l-1,min(7,max(1,l//4)))).astype(int)
            if len(ix)==1:
                result.append(w.mean(-1,keepdims=True))
            else:
                v=np.sort(w,axis=-1)[...,ix]
                v[...,1::2]-=w.mean(-1,keepdims=True)
                result.append(v)
    return np.concatenate(result,axis=-1).reshape(len(x),-1)


def _relations(a,b):
    N,c,t=a.shape
    x=normalized(a)
    idx=line(t,96)
    parts=[a.mean(2),a.std(2),np.abs(np.diff(a)).mean(2),x[:,:,idx],
           np.diff(x)[:,:,line(t-1,64)]]
    for d in (0,1,2,4,8,16,32,64):
        if 2*d>=t:
            break
        u=x[:,:,:t-d]
        v=x[:,:,d:]
        parts.append((u@v.transpose(0,2,1))/(t-d))
        if d:
            parts.append(np.abs(u-v).mean(2))
    return np.column_stack([p.reshape(N,-1) for p in parts])


class Signals:
    def __init__(self,budget=Budget()):
        self.b=budget

    def fit(self,x):
        x=input_array(x)
        self.shape=x.shape[1:]
        self.it=line(x.shape[-1],self.b.width)
        self.ic=line(x.shape[1],self.b.channels)
        a=safe(x[...,self.it])
        self.mu=a.mean(axis=(0,2),keepdims=True)
        self.sd=np.maximum(a.std(axis=(0,2),keepdims=True),1.e-8)
        z=self.scale(a)
        r=np.random.default_rng(self.b.seed)
        self.P=projections(x.shape[1],self.b.projections,r)
        self.filters=[_bank(z,self.P,self.b,k,r) for k in [0,1]]
        return self

    def scale(self,a):
        return np.clip((a-self.mu)/self.sd,-20,20)

    def transform(self,x,families=FAMILIES):
        x=input_array(x)
        if x.shape[1:]!=self.shape:
            raise ValueError('time or channel count changed')
        z=self.scale(safe(x[...,self.it]))
        result={}
        for k in families:
            if k=='R':
                f=np.hstack([_regions(view(z,self.P,i,False),*self.filters[i][0]) for i in [0,1]])
            elif k=='H':
                f=np.hstack([_matches(view(z,self.P,i,True),*self.filters[i][1]) for i in [0,1]])
            elif k=='Q':
                f=_distribution(safe(z[:,self.ic]),self.b)
            elif k=='X':
                f=_relations(safe(z[:,self.ic]),self.b)
            else:
                raise KeyError(k)
            result[k]=safe(f)
        return result

    def arrays(self):
        state={k:getattr(self,k) for k in ['it','ic','mu','sd','P']}
        for i,pair in enumerate(self.filters):
            for j,seq in enumerate(pair):
                for k,u in enumerate(seq):
                    state[f'f{i}{j}{k}']=u
        return dict(shape=list(self.shape),budget=asdict(self.b)),state

    @classmethod
    def restore(cls,desc,data):
        inst=cls(Budget(**desc['budget']))
        inst.shape=tuple(desc['shape'])
        for k in ['it','ic','mu','sd','P']:
            setattr(inst,k,data[k])
        inst.filters=[tuple(tuple(data[f'f{i}{j}{k}'] for k in range(4-j))
                            for j in range(2)) for i in range(2)]
        return inst
