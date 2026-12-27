"""Optional, fit-only signal compression rules for input-budget experiments."""
import numpy as np
from signals import safe,line


def relevance(a,y):
    # The same descriptors for every channel, fitted on training rows only.
    n,c,t=a.shape
    fft=np.log1p(abs(np.fft.rfft(a,axis=2))/np.sqrt(t))
    stats=[]
    for raw,parts in ((a,12),(fft,8)):
        for p in np.array_split(raw,min(parts,raw.shape[2]),axis=2):
            stats.extend([p.mean(-1),p.std(-1)])
    v=np.stack(stats,axis=2)
    v=np.clip((v-v.mean(0))/np.maximum(1.e-9,v.std(0)),-6,6)
    v-=v.mean(0)
    count=y.sum(0)
    totals=y.T@v.reshape(n,-1)
    avg=totals/np.maximum(1,count[:,None])
    # Between-class component, divided by total energy.
    spread=(avg*totals).sum(0).reshape(c,-1).sum(1)
    energy=(v*v).sum((0,2))
    s=spread/np.maximum(energy,1.e-9)
    m=v.transpose(1,0,2).reshape(c,-1)
    m/=np.maximum(1.e-9,np.sqrt((m*m).sum(1,keepdims=True)))
    return s,np.clip(abs(m@m.T),0,1)


def selection(a,y,style,limit=24,seed=1705):
    c=a.shape[1]
    if c<=limit:
        return np.arange(c)
    if style=='even':
        return line(c,limit)
    if style=='random':
        return np.sort(np.random.default_rng(seed).choice(c,limit,replace=False))
    s,R=relevance(a,y)
    if style=='score':
        return np.sort(np.argsort(-s,kind='stable')[:limit])
    if style!='diverse':
        raise KeyError(style)
    chosen=[]
    redundant=np.zeros(c)
    for j in range(limit):
        value=s*(1.-.75*redundant**2)
        value[chosen]=-np.inf
        idx=value.argmax()
        chosen.append(idx)
        redundant=np.maximum(redundant,R[idx])
    return np.sort(chosen)


def rotate(a,v,style,limit=24,seed=1705):
    c=a.shape[1]
    mu=a.mean((0,2),keepdims=True)
    sd=np.maximum(1.e-9,a.std((0,2),keepdims=True))
    x=np.clip((a-mu)/sd,-10.,10.)
    if style=='pca':
        w,u=np.linalg.eigh((x@x.transpose(0,2,1)).sum(0))
        W=u.T[-limit:][::-1]
        W=W*np.where(W[np.arange(len(W)),abs(W).argmax(1)]<0,-1,1)[:,None]
    elif style=='sign':
        W=np.random.default_rng(seed).choice([-1.,1.],(limit,c))/np.sqrt(c)
    else:
        raise KeyError(style)
    return safe(W@x),safe(W@np.clip((v-mu)/sd,-10.,10.))


def compress(x,style,count=1024):
    t=x.shape[-1]
    if t<=count:
        return x
    if style=='point':
        return safe(x[...,line(t,count)])
    if style=='mean':
        edges=np.floor(np.linspace(0,t,count+1)).astype(int)
        return safe(np.add.reduceat(x,edges[:-1],axis=-1)/np.diff(edges))
    if style=='pair':
        ids=np.arange(count)
        lo=np.floor((ids+.25)*t/count).astype(int)
        hi=np.floor((ids+.75)*t/count).astype(int)
        return safe((x[...,lo]+x[...,hi])*.5)
    raise KeyError(style)
