"""Performance descriptors and a small portable, group-balanced ridge forecaster.

No file readers, task identities, validation scores or test labels are used by
the query functions. Report target-space extrapolation explicitly.
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy.linalg import solve
from signals import Budget,Signals,FAMILIES,normalized,safe,line
from circuits import Features,mix,rbf,loo
from routing import route,screen_errors,subset
from frequency import spectrum

BASE=Budget()
LONG=Budget(width=1024)
WIDE=Budget(width=1024,dilations=8,filters=84,cuts=4,groups=24,projections=32,channels=12,depth=4)
SMALL=Budget(width=192,dilations=3,filters=18,cuts=2,groups=4,projections=10,channels=6,depth=2)
RECIPES=('base_R','base_RH','base','wide_R','wide_RH','wide','wide_C','wide_radial_C')
ATTR=('convolution random dilation multiscale pooled linear threshold max fixed differences '
      'competition tree ensemble moments catch22 fourier quantiles symbolic histogram '
      'nearest bigram neural learned residual').split()


def branches(k):
    if k.endswith('_RH'):
        return 'RH'
    if k.endswith('_R'):
        return 'R'
    if k.endswith('_C'):
        return 'RHQXC'
    return 'RHQX'


def operator(attributes):
    names=set(attributes.split())
    if names-set(ATTR):
        raise ValueError(names-set(ATTR))
    return np.array([int(c in names) for c in ATTR],float)


def code(k):
    items=branches(k)
    names='convolution random dilation multiscale pooled linear threshold fixed differences'
    if 'H' in items:
        names+=' competition'
    if 'Q' in items:
        names+=' fourier quantiles moments'
    return np.r_[operator(names),int(k.startswith('wide')),len(items),int('C' in items),
                 int('radial' in k),int(len(items)>=4),0.]


def paper_code(attributes):
    # No filter counts or implementation costs imputed for older algorithms.
    return np.r_[operator(attributes),np.zeros(5),1.]


def gram(g):
    g=g.reshape(len(g),-1)
    u=g-g.mean(0)
    u=u/np.maximum(1.e-7,u.std(0))
    return u@u.T/u.shape[1]


def neighborhood(x,Y):
    K=gram(x)
    dist=K.diagonal()[:,None]+K.diagonal()-2*K
    same=(Y@Y.T)>0
    other=~same
    np.fill_diagonal(same,False)
    ratio=(dist[same].mean()/max(1.e-9,dist[other].mean())) if same.any() and other.any() else 1.
    np.fill_diagonal(dist,np.inf)
    idx=np.argsort(dist,axis=1,kind='stable')
    results=[ratio]
    for n in [1,3,5]:
        z=Y[idx[:,:min(n,len(x)-1)]].mean(1)
        top=z==z.max(1,keepdims=True)
        results.extend([np.mean(np.sum(z*Y,axis=1)),np.mean((top*Y).sum(1)/top.sum(1))])
    return results


def static(x,Y,ix):
    z=safe(x[ix][:,line(x.shape[1],8)][:,:,line(x.shape[-1],192)])
    u=normalized(z)
    p=Y.mean(0)
    dims=[len(Y),Y.shape[1],x.shape[1],x.shape[2],len(Y)/Y.shape[1]]
    f=[*np.log(np.asarray(dims,float)),p.max(),p.min(),float(p@p),np.mean(z==0.),
       np.log1p(np.mean(abs(z))),np.log1p(z.std()),np.mean(z.std(-1)<1.e-9),
       np.mean(abs(np.diff(u,axis=2))),np.mean(abs(u)>2.)]
    for lag in [1,2,4,8]:
        f.append(np.mean(u[:,:,lag:]*u[:,:,:-lag]))
    q=Y[ix]
    near=[*neighborhood(u,q),*neighborhood(np.diff(u),q)]
    return np.array(f),np.array(near)


def summaries(block,y):
    e=loo(block.k,y)
    n=len(y)
    s=y-e
    hit=(s.argmax(1)==y.argmax(1)).mean()
    q=np.sort(s,axis=1)
    gap=float(np.mean(q[:,-1]-q[:,-2]))
    mse=np.sum(e*e)/n
    eff=np.trace(block.k)**2/(n*max(1.e-10,float(np.sum(block.k**2))))
    return np.array([hit,mse,gap,eff])


def aggregate(g,Y,mode):
    part=branches(mode)
    items={k:g[k] for k in part}
    if len(part)<=2:
        return mix(list(items.values()))
    return mix(list(items.values()),route(screen_errors(items,Y)))


def pilot(x,Y,ix):
    # Only compact features, and all statistics use these rows alone.
    a=x[ix]
    y=Y[ix]
    state=Signals(SMALL).fit(a)
    feats=state.transform(a)
    feats['C']=spectrum(a,channels=12)
    bank={}
    for k,v in feats.items():
        f=Features.fit(v)
        bank[k]=f.gram(v[:1])
    nonlinear={k:mix([z,rbf(z,z.k.diagonal(),np.array([z.k[0,0]]))]) for k,z in bank.items()}
    stats={k:summaries(aggregate(nonlinear if 'radial' in k else bank,y,k),y) for k in RECIPES}
    return np.stack([stats[k] for k in RECIPES])


def inputs(x,Y):
    start=time.perf_counter()
    ix=subset(Y.argmax(1),96)
    a,b=static(x,Y,ix)
    t=time.perf_counter()
    c=pilot(x,Y,ix)
    costs=np.stack([complexity(x.shape,k) for k in RECIPES])
    return dict(raw=a,near=b,short=c,complexity=costs,stat_s=t-start,pilot_s=time.perf_counter()-t,
                rows=len(ix))


def complexity(shape,recipe):
    n,c,t=shape
    b=WIDE if recipe.startswith('wide') else BASE
    w=min(t,b.width)
    paths=branches(recipe)
    d=len(np.unique(np.geomspace(1,max(1,(w-1)//8),b.dilations).round()))
    r=2*d*b.filters*b.cuts*4
    h=2*d*b.groups*8*4*int('H' in paths)
    q=int('Q' in paths)*min(c,b.channels)*7*4*2**(b.depth+1)
    a=int('X' in paths)*(min(c,b.channels)*160+min(c,b.channels)**2*7)
    f=int('C' in paths)*(min(c,24)**2*4+min(c,24)*23)
    width=r+h+q+a+f
    draws=d*2*(b.filters*9+b.groups*8*9*int('H' in paths))
    return np.r_[np.log1p([n,c,t,w,n*c*w,n*w*draws,width,n*width,n*n*width,n**3*len(paths),
                              n*min(c,24)**3*int('C' in paths)]),
                 int('radial' in recipe),int(len(paths)>=4)]


def design(raw,near,short,attr,channel,post=None):
    more=channel in ('landmark','pilot','post')
    a=np.r_[raw,near] if more else raw
    a=np.broadcast_to(a,(len(attr),len(a)))
    # Only a small set of task/structure interactions, shared across methods.
    z=attr[:,[0,6,8,10,15,16,24,25,26,27,28]]
    b=np.column_stack([a,attr,(a[:,[0,1,2,3,5,12,14],None]*z[:,None,:]).reshape(len(a),-1)])
    if channel in ['pilot','post']:
        b=np.column_stack([b,short])
    if channel=='post':
        b=np.column_stack([b,post])
    return b


@dataclass
class Predictor:
    mean:np.ndarray
    sd:np.ndarray
    coef:np.ndarray
    bias:float

    @classmethod
    def fit(cls,X,y,w,penalty=.1):
        X=np.asarray(X,float)
        w=np.asarray(w,float)
        w/=w.sum()
        a=w@X
        t=w@y
        scales=np.sqrt(w@((X-a)**2))
        scales=np.where(scales<1.e-7,1.,scales)
        z=(X-a)/scales
        G=z.T@(z*w[:,None])+np.eye(z.shape[1])*penalty
        coef=solve(G,z.T@(w*(y-t)),assume_a='pos')
        return cls(a,scales,coef,float(t))

    def predict(self,X):
        return self.bias+np.clip((X-self.mean)/self.sd,-6,6)@self.coef

    def export(self):
        return dict(mean=self.mean.tolist(),sd=self.sd.tolist(),coef=self.coef.tolist(),bias=self.bias)

    @classmethod
    def load(cls,data):
        return cls(np.array(data['mean']),np.array(data['sd']),np.array(data['coef']),float(data['bias']))
