"""Outer data boundary. Only the scorer may load test labels."""
from shared import WORK,OUT,ROOT,np,pd,shafile,table,save,digest,seedof
from archive20 import PANEL,sources
from execute import compact
from collections import Counter
from pathlib import Path

DATA=WORK/'holdout'
CACHE=WORK/'panel25'
CACHE.mkdir(exist_ok=True)
DATASET_SEED=2501


def file(d,split):
    if d not in PANEL or split not in ('TRAIN','TEST'):
        raise ValueError("not the preregistered outer panel")
    name=d+'_'+split+'.ts'
    f=DATA/name
    row=sources.catalogue()[name]
    if f.stat().st_size!=row['size'] or sources.hashes(f)[1]!=row['checksum'].split(':')[1]:
        raise ValueError("unverified archive")
    return f


def fields(path):
    data=False
    with path.open('rb') as inp:
        for raw in inp:
            raw=raw.strip()
            if not raw or raw.startswith(b'#'):
                continue
            if not data:
                data=raw.lower().startswith(b'@data')
                continue
            yield raw
    if not data:
        raise ValueError('missing data header')


def label(s):
    return s.decode('latin1').strip().casefold()


def vectors(d,split):
    f=file(d,split)
    loc=CACHE/(d+'_'+split+'.npz')
    if not loc.exists():
        c=t=0
        xx=[]
        yy=[]
        missing=0
        for row in fields(f):
            a,b=row.rsplit(b':',1)
            if split=="TRAIN":
                yy.append(label(b))
            # Never decode or retain labels of the test partition.
            del b,row
            if not c:
                c=a.count(b':')+1
                t=a.split(b':',1)[0].count(b',')+1
                ic=np.linspace(0,c-1,min(c,24),dtype=int)
                it=np.linspace(0,t-1,min(t,512),dtype=int)
            cols=a.split(b':')
            if len(cols)!=c or any(z.count(b',')!=t-1 for z in cols):
                raise ValueError('unexpected variable lengths')
            v=np.fromstring(a.replace(b'?',b'nan').replace(b':',b','),dtype=np.float32,sep=',')
            if len(v)!=c*t:
                raise ValueError('parse failure')
            v=v.reshape(c,t)
            if not np.isfinite(v).all():
                for k in np.flatnonzero(~np.isfinite(v).all(-1)):
                    ok=np.where(np.isfinite(v[k]))[0]
                    missing+=t-len(ok)
                    v[k]=np.interp(np.arange(t),ok,v[k,ok]) if len(ok) else 0.
            xx.append(v[np.ix_(ic,it)])
        x=compact(np.stack(xx))
        del xx
        tmp=loc.with_suffix('.temp.npz')
        np.savez(tmp,x=x,y=np.asarray(yy,dtype=str),c=c,t=t,missing=missing,
                 raw_sha=shafile(f))
        tmp.replace(loc)
    with np.load(loc,allow_pickle=False) as z:
        x,y=z['x'],z['y']
        assert len(y)==(len(x) if split=='TRAIN' else 0)
        assert str(z['raw_sha'])==shafile(f)
        meta=dict(dataset=d,split=split,n=len(x),original_channels=int(z['c']),
             original_steps=int(z['t']),channels=x.shape[1],steps=x.shape[2],
             missing=int(z['missing']),raw_sha=str(z['raw_sha']))
    return x,y,meta


def hashes(x):
    # Exact equality after the same finite projection used by the candidate.
    def one(a):
        z=a.astype('<f4',copy=True)
        z[z==0]=0
        return digest(str(z.shape).encode()+z.tobytes())
    return np.array([one(a) for a in x])


def splits(y,keys,seed):
    rng=np.random.default_rng(seed)
    _,ix=np.unique(keys,return_index=True)
    ix=np.sort(ix)
    i,j=[],[]
    for c in np.unique(y):
        ids=rng.permutation(ix[y[ix]==c])
        if not len(ids):
            raise ValueError("a class lost all cases after duplicate removal")
        n=max(1,round(.25*len(ids))) if len(ids)>1 else 0
        i.append(ids[n:])
        j.append(ids[:n])
    def take(groups,cap):
        first=[x[0] for x in groups if len(x)]
        rest=np.concatenate([x[1:] for x in groups])
        return rng.permutation(np.array(first+list(rng.permutation(rest)[:max(0,cap-len(first))]),int))
    a,b=take(i,512),take(j,256)
    if len(b)==0 or not set(keys[a]).isdisjoint(keys[b]):
        raise ValueError("bad inner split")
    return a,b


def train(d):
    x,y,m=vectors(d,'TRAIN')
    classes,ids=np.unique(y,return_inverse=True)
    return x,ids,classes,m


def query(d):
    x,labels,m=vectors(d,'TEST')
    assert not len(labels)
    return x,m
