"""Controlled 11B extensions. All fitted transforms use only the provided fit data."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys, itertools, hashlib, tempfile, time, json, requests
import numpy as np
import pandas as pd
from scipy.linalg import solve
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/cycle2'
CACHE=Path(tempfile.gettempdir())/'mrs-public-phase03-v1'
sys.path.insert(0,str(ROOT/'src/phase11b'))
from local import normalize, dilations, windows, FILTERS

POOLS=['PPV','ZC','MPV','MIPV','LSPV']
VIEWS=['raw','diff','mix']
BASE=np.array([b<<s for s in (0,5) for b in (1,2,4,8,16)]+[33,66,132,264,528])
MASKS=np.arange(1,1024)
W=((MASKS[:,None]>>np.arange(10))&1).astype(float)
W/=W.sum(1,keepdims=True)
def group(d):
    for family in ('SonyAIBO','DistalPhalanx','Cricket','Freezer','ToeSegmentation','InsectEPG','GunPoint','UWave','uWave','Lightning','ECG','MiddlePhalanx','ProximalPhalanx','Face','Shapes','Ford','TwoLeadECG'):
        if d.startswith(family):return family
    return d
def manifests():
    df=pd.concat([pd.read_csv(ROOT/f'results/{p}.csv') for p in ('phase03/sources','phase03/extra_sources','phase11/sources','phase11b/sources')])
    return df.loc[df.file.str.endswith('_TRAIN.ts')].sort_values('file').drop_duplicates('file')
def fetch(row):
    p=CACHE/row.file
    if not p.exists():
        r=requests.get(row.url,timeout=60)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==row.sha256
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(r.content)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row.sha256
    return read(p)
def read(p):
    lines=p.read_text(encoding='latin1').lower().split('@data')[-1].strip().splitlines()
    a=[x.rsplit(':',1) for x in lines if x.strip() and not x.startswith('#')]
    x=np.stack([np.fromstring(x,sep=',') for x,y in a])
    assert np.isfinite(x).all() and x.shape[1]>=10
    return x,np.array([y.strip() for x,y in a])
def unique(x,y):
    _,i=np.unique(x,axis=0,return_index=True)
    i=np.sort(i)
    return x[i],y[i]
def split(y,seed=418):
    rng=np.random.default_rng(seed)
    fit=[]; val=[]
    for c in np.unique(y):
        ix=rng.permutation(np.flatnonzero(y==c))
        k=max(1,round(.25*len(ix))) if len(ix)>1 else 0
        fit.append(ix[k:]);val.append(ix[:k])
    def take(lists,n):
        order=[v for r in itertools.zip_longest(*lists) for v in r if v is not None]
        return rng.permutation(order[:n])
    i,j=take(fit,128),take(val,96)
    assert set(y[i])==set(y) and len(j) and not set(i)&set(j)
    return i,j
def labels(y):
    return np.eye(np.unique(y).size)[np.unique(y,return_inverse=True)[1]]
def score(K,L,Y,alpha=.1):
    a=K.copy()
    a.flat[::len(a)+1]+=alpha*len(a)
    return L@solve(a,Y-Y.mean(0),assume_a='pos',check_finite=False)+Y.mean(0)
def pool(z):
    pos=z>0
    n=z.shape[1]
    hit=pos.sum(1)
    t=np.arange(1,n+1,dtype=np.int32)[None,:,None]
    den=np.maximum(1,hit)
    run=t-np.maximum.accumulate(np.where(pos,0,t),axis=1)
    return [hit/n,(pos[:,1:]!=pos[:,:-1]).mean(1) if n>1 else hit*0.,
            np.maximum(z,0).sum(1)/den,np.where(hit,((pos*t).sum(1)/den-1)/max(1,n-1),-1.),
            run.max(1)/n]
def features(x,params=None):
    z=normalize(x)
    cuts={} if params is None else params
    blocks=[[] for _ in range(10)]
    for v,signal in enumerate([z,np.diff(z,axis=1)]):
        for d in dilations(signal.shape[1]):
            win=windows(signal,d)
            n,t,_=win.shape
            if params is None:
                ix=np.random.default_rng(371+d).choice(n*t,min(n*t,4096),replace=False)
                cuts[v,d]=np.quantile(win[ix//t,ix%t]@FILTERS,[.25,.5,.75],axis=0).astype('f')
            local=[[] for _ in range(5)]
            for j in range(0,n,16):
                conv=np.ascontiguousarray(win[j:j+16])@FILTERS
                stats=[pool(conv-b) for b in cuts[v,d]]
                for k in range(5):local[k].append(np.hstack([s[k] for s in stats]))
            for k in range(5):blocks[v*5+k].append(np.vstack(local[k]))
    return [np.hstack(a) for a in blocks],cuts
def describe(x):
    z=normalize(x).astype(float)
    dif=np.diff(z,axis=1)
    return dict(length=x.shape[1],rough=np.mean(dif**2),peaks=np.mean(z**4),
        turn=np.mean(dif[:,:-1]*dif[:,1:]<0),centroid=np.mean(abs(z)),drift=np.mean(abs(z[:,0]-z[:,-1])))
def kernel(a,b):
    mu=a.mean(0)
    sd=a.std(0)
    inv=np.divide(1.,sd,out=np.zeros_like(sd),where=sd>1e-7)
    inv/=max(1,(inv>0).sum())**.5
    A=(a-mu)*inv
    B=(b-mu)*inv
    return A@A.T,B@A.T,mu,inv
def probe(K,Y):
    """No fitted classifier. Same-class kernel alignment and leave-one-out neighbor vote."""
    G=Y-Y.mean(0)
    ky=G@G.T
    a=K.copy()
    np.fill_diagonal(a,-np.inf)
    idx=a.argmax(1)
    return dict(alignment=(K*ky).sum()/max(1e-10,np.linalg.norm(K)*np.linalg.norm(ky)),
                nearest=(Y[idx]*Y).sum()/len(Y),norm=np.mean(K**2),trace=K.trace()/len(K))
def run(row):
    start=time.perf_counter()
    d=row.file[:-9]
    x,y=fetch(row)
    n=len(y)
    x,y=unique(x,y)
    i,j=split(y)
    a,cuts=features(x[i])
    b,_=features(x[j],cuts)
    Y=labels(y[i])
    truth=np.searchsorted(np.unique(y[i]),y[j])
    meta=dict(dataset=d,group=group(d),fit=len(i),valid=len(j),classes=Y.shape[1],removed=n-len(y),
              majority=Y.mean(0).max(),**describe(x[i]))
    K=[];L=[]; info=[]
    for m,(u,v) in enumerate(zip(a,b)):
        k,l,_,_=kernel(u,v)
        K.append(k);L.append(l)
        info.append(dict(dataset=d,branch=m,**probe(k,Y)))
    K=np.array(K);L=np.array(L)
    assert np.isfinite(K).all() and np.isfinite(L).all()
    tick=time.perf_counter()
    rows=[]
    for mask,w in enumerate(W,1):
        k=(w@K.reshape(10,-1)).reshape(K.shape[1:])
        l=(w@L.reshape(10,-1)).reshape(L.shape[1:])
        pred=score(k,l,Y).argmax(1)
        rows.append(dict(dataset=d,mask=mask,correct=int((pred==truth).sum()),n=len(j)))
    meta.update(bank_s=tick-start,solve_s=time.perf_counter()-tick,unique_grams=len(np.unique(K.reshape(10,-1),axis=0)))
    return rows,meta,info
def save(df,name):
    pd.DataFrame(df).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g',lineterminator='\n')
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    print('available',len(manifests()),flush=True)
    all_rows=[];meta=[];info=[]
    with threadpool_limits(1):
        for row in manifests().iloc[:int(sys.argv[1])].itertuples():
            a,m,b=run(row)
            print(m['dataset'],m['fit'],m['valid'],round(m['bank_s'],2),round(m['solve_s'],2),m['unique_grams'],flush=True)
            all_rows.extend(a);meta.append(m);info.extend(b)
    save(all_rows,'trials');save(meta,'profiles');save(info,'probes')
