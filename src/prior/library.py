"""Twelve candidate families and a bounded data-only sketch for predicting their utility."""
from inputs import np
from compose import (average,gram,logfft,units,bands,angle,logcov,lagged,cumulative,
                     intervals,summary,haar,trajectory)
from local import FILTERS,windows
from scipy.stats import rankdata
from scipy.ndimage import uniform_filter1d

NAMES=('aligned','standard','integral','blocks','frequency','wavelet',
       'lag','covariance','geometry','motif','edge','direction')

def sample(y,n):
    if len(y)<=n:return np.arange(len(y))
    rng=np.random.default_rng(1121)
    order=rng.permutation(len(y))
    lab=y.argmax(1)[order]
    # Class round-robin sampling with random order within each label.
    counts=np.zeros(y.shape[1],int)
    pos=np.empty(len(lab),int)
    for i,v in enumerate(lab):
        pos[i]=counts[v]
        counts[v]+=1
    return order[np.argsort(pos,kind='stable')[:n]]

def limit_channels(a,n):
    return a if a.shape[1]<=n else a[:,np.linspace(0,a.shape[1]-1,n,dtype=int)]

def local_stats(x):
    """Sparse dilation bank with magnitude and position-sensitive pooling."""
    z=units(limit_channels(x,10)).astype(np.float32)
    n,c,t=z.shape
    rng=np.random.default_rng(1109)
    pieces=[]
    for d in np.unique(np.rint(np.geomspace(1,max(1,t//12),5)).astype(int)):
        w=windows(z.reshape(n*c,t),d)
        filt=FILTERS[:,rng.choice(84,24,replace=False)].copy()
        part=[]
        chunk=max(1,32768//w.shape[1])
        for i in range(0,len(w),chunk):
            r=np.ascontiguousarray(w[i:i+chunk])@filt
            pos=r>0
            u=np.maximum(r,0)
            part.append(np.hstack([pos.mean(1),u.mean(1),r.max(1),r.min(1),
                                   (r>2).mean(1),pos[:,:max(1,r.shape[1]//2)].mean(1)]))
        pieces.append(np.vstack(part).reshape(n,-1))
    return np.hstack(pieces)

def features(key,x):
    if key=='aligned':return (x,)
    if key=='standard':return (units(x),np.diff(units(x)))
    if key=='integral':return (cumulative(x),cumulative(units(x)))
    if key=='blocks':return (summary(x),intervals(x))
    if key=='frequency':return (logfft(x),logfft(np.diff(x)),logfft(units(x)))
    if key=='wavelet':return (haar(x),haar(np.diff(x)))
    if key=='lag':return (lagged(x),lagged(cumulative(x)),lagged(np.diff(x)))
    if key=='covariance':return (logcov(np.diff(x)),logcov(units(x)),bands(x))
    if key=='geometry':return (trajectory(x),trajectory(cumulative(x)),logcov(x))
    if key=='motif':return (local_stats(x),)
    if key=='edge':return (local_stats(np.diff(x)),)
    if key=='direction':return (intervals(angle(x)),logfft(angle(x)),intervals(units(x)))
    raise KeyError(key)

def build(key,x,v):
    return average([gram(a,b).scale() for a,b in zip(features(key,x),features(key,v))])

def summary_proxies(x,*,case_aligned=False):
    """The default preserves the published 11K feature layout for replication.

    New training and inference must both use case_aligned=True. Otherwise
    the covariance approximation flattens two batches along the sample axis.
    """
    z=units(x)
    dx=np.diff(z)
    sp=np.abs(np.fft.rfft(z,axis=-1))[...,1:]
    def coarse(a,n=12):
        return np.stack([u.mean(-1) for u in np.array_split(a,min(n,a.shape[-1]),axis=2)],axis=-1)
    def cc(a):
        return (a@a.transpose(0,2,1))/a.shape[-1]
    def norms(a):
        return np.hstack([a.mean(-1),a.std(-1),np.diff(a).std(-1),a.min(-1),a.max(-1)])
    def rough(a):
        return np.hstack([(a>0).mean(-1),abs(a).mean(-1),a.max(-1),a.min(-1)])
    def lags(a):
        return np.stack([(a[...,i:]*a[...,:-i]).mean(-1) for i in [1,2,4,8] if i<a.shape[-1]],axis=-1)
    return [coarse(x),coarse(z),coarse(z.cumsum(-1)),norms(x),coarse(sp),norms(np.diff(x)),
            lags(z),np.stack([cc(z),cc(dx)],axis=1 if case_aligned else 0),cc(x-x.mean(-1,keepdims=True)),
            rough(z-uniform_filter1d(z,5,axis=-1)),rough(np.diff(dx)),coarse(angle(x))]

def sketch(x,y,*,case_aligned=False):
    """No candidate bank construction, KRR fit, or validation set is needed here."""
    a=sample(y,80)
    z=limit_channels(x[a],10)
    if z.shape[2]>384:z=z[:,:,np.linspace(0,z.shape[2]-1,384,dtype=int)]
    target=y[a]@y[a].T
    np.fill_diagonal(target,0)
    valid=target.sum(1)>0
    diff=1-target-np.eye(len(a))
    diag=np.triu_indices(len(a),1)
    lab=target[diag]
    def corr(u,v):
        u=u-u.mean();v=v-v.mean()
        return (u@v)/max(1.e-10,np.linalg.norm(u)*np.linalg.norm(v))
    rows=[]
    for u in summary_proxies(z,case_aligned=case_aligned):
        f=u.reshape(len(a),-1)
        f=(f-f.mean(0))/np.maximum(1e-12,f.std(0))
        g=(f@f.T)/f.shape[1]
        d=np.maximum(0.,g.diagonal()[:,None]+g.diagonal()-2*g)
        high=np.median(d[diag])
        r=np.exp(-d/max(1.e-9,high))
        within=(r*target).sum(1)/np.maximum(1,target.sum(1))
        between=(r*diff).sum(1)/np.maximum(1,diff.sum(1))
        nearest=np.argmin(d+np.eye(len(d))*1e10,axis=1)
        rows.append([corr(g[diag],lab),corr(r[diag],lab),
                     (within-between)[valid].mean() if valid.any() else 0.,
                     target[np.arange(len(a)),nearest].mean(),np.std(d[diag])])
    raw=np.array(rows)
    p=y.mean(0);q=units(z)
    global_info=np.array([np.log(len(x)),np.log(x.shape[1]),np.log(x.shape[2]),np.log(len(p)),
                          p.max(),np.mean(abs(np.diff(q))),np.mean(q[...,1:]*q[...,:-1]),
                          np.mean(q**4),np.mean(abs(np.fft.rfft(q,axis=-1)).max(-1)/q.shape[-1])])
    shared=np.r_[global_info,raw[:,0],raw[:,1]]
    meta=np.column_stack([np.tile(shared,(len(raw),1)),np.eye(len(raw)),raw,
                          rankdata(raw,axis=0)/len(raw)])
    if not np.isfinite(meta).all():raise ValueError('Nonfinite task descriptor')
    return meta
