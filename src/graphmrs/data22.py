"""Deterministic sampling, descriptors for the pre-fit query, and internal checks."""
from shared import WORK, np, pd, digest, seedof, table
from execute import compact,line,zscore


def reps(split):
    frame=table("20/sources")
    return list(frame[(frame.split==split)&(frame.representative==1)].dataset)


def order22():
    return sorted(reps('prior'),key=lambda d:seedof('oof22/'+d))


def fold22(d):
    return order22().index(d)%5


def stage_split(d,seed=2207):
    with np.load(WORK/'dev'/(d+'.npz'),allow_pickle=False) as z:
        x,y=compact(z['x']),z['y']
    # Deduplicate what the learner actually sees, even within the training partition.
    _,ix=np.unique(x.reshape(len(x),-1),axis=0,return_index=True)
    ix=np.sort(ix)
    r=np.random.default_rng(seedof((d,seed)))
    tr,va=[],[]
    for c in np.unique(y[ix]):
        ids=r.permutation(ix[y[ix]==c])
        n=max(1,round(.25*len(ids))) if len(ids)>1 else 0
        tr.append(ids[n:])
        va.append(ids[:n])
    def take(groups,cap):
        # Stratification followed by a proportional cap with at least one per class.
        mandatory=np.array([g[0] for g in groups if len(g)],dtype=int)
        tail=np.concatenate([g[1:] for g in groups])
        return r.permutation(np.r_[mandatory,r.permutation(tail)[:max(0,cap-len(mandatory))]])
    i,j=take(tr,256),take(va,128)
    assert len(j)>0 and set(y[j])<=set(y[i]) and not set(i)&set(j)
    _,yi=np.unique(y[i],return_inverse=True)
    yj=np.searchsorted(np.unique(y[i]),y[j])
    return x[i],yi,x[j],yj,dict(dataset=d,fit_n=len(i),val_n=len(j),classes=len(set(yi)),
              removed=len(x)-len(ix),seed=seed,train_hash=digest(i.astype('<i8').tobytes()),
              valid_hash=digest(j.astype('<i8').tobytes()))


def describe(x,y):
    """All inputs available at deployment before fitting a candidate model."""
    n,c,t=x.shape
    ix=np.random.default_rng(2220).permutation(n)[:128]
    a=x[ix][:,line(c,12)][:,:,line(t,192)].astype(float)
    count=np.unique(y,return_counts=True)[1]
    q=count/count.sum()
    z=zscore(a)
    def summarize(a):
        return [a.mean(),a.std(),np.median(a)]
    meta=[np.log(n),np.log(c),np.log(t),np.log(len(q)),np.log(n/len(q)),q.max(),
          -q@np.log(q)/np.log(max(2,len(q))),q.std(),float(c>1),
          np.log1p(a.std()),np.mean(np.abs(a)<1.e-8)]
    meta+=summarize(np.log1p(a.std(2)))
    meta+=summarize(np.log1p(np.abs(a.mean(2))))
    for lag in [1,2,4,8]:
        meta+=summarize((z[:,:,lag:]*z[:,:,:-lag]).mean(2))
    raw=np.abs(np.fft.rfft(z,axis=-1))
    s=raw/np.maximum(raw.sum(-1,keepdims=True),1.e-7)
    meta+=summarize(s.max(-1))+summarize(s[:,:,:max(2,s.shape[-1]//6)].sum(-1))
    for v in (a,z,np.diff(z),raw):
        b=v.reshape(len(ix),-1)
        b=(b-b.mean(0))/np.maximum(1.e-7,b.std(0))
        mat=b@b.T/b.shape[1]
        dist=mat.diagonal()[:,None]+mat.diagonal()[None,:]-2*mat
        same=y[ix,None]==y[ix][None,:]
        np.fill_diagonal(same,False)
        np.fill_diagonal(dist,np.inf)
        match=same[np.arange(len(ix)),dist.argmin(1)]
        meta.extend([match.mean(),np.median(dist.min(1)),mat.diagonal().mean()])
    out=np.array(meta,dtype='f4')
    assert np.isfinite(out).all()
    return out
