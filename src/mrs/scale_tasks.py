"""One additional proportional split of each development TRAIN, never an external test."""
from tasks import dev,labels,cases,digest,origin,np,pd,save,DEVELOPMENT,CACHE
from routing import subset

DIR=CACHE/'scale-17-v1'
DIR.mkdir(exist_ok=True)
SEED=1702


def indices(x,y,seed=SEED,n=768,m=256):
    rng=np.random.default_rng(seed)
    filtered=np.sort(np.unique(cases(x),return_index=True)[1])
    left=[]; right=[]
    for c in np.unique(y[filtered]):
        ids=rng.permutation(filtered[y[filtered]==c])
        cut=max(1,round(len(ids)*.25)) if len(ids)>1 else 0
        left+=ids[cut:].tolist()
        right+=ids[:cut].tolist()
    i=rng.permutation(left)
    j=rng.permutation(right)
    a=i[subset(y[i],n,seed)]
    b=j[subset(y[j],m,seed+1)]
    assert len(b) and not set(a)&set(b) and set(y[a])>=set(y[b])
    return a,b,len(filtered)


def sample(d):
    x,y=dev(d)
    i,j,unique=indices(x,y)
    a=x[i]
    b=x[j]
    Y=labels(y[i])
    t=np.searchsorted(np.unique(y[i]),y[j])
    meta=dict(dataset=d,group=origin(d),n=len(j),fit=len(i),source_rows=len(x),classes=Y.shape[1],
          channels=x.shape[1],steps=x.shape[-1],duplicates=len(x)-unique,
          tr=digest(i),va=digest(j),xhash=digest(a),vhash=digest(b),yhash=digest(Y),thash=digest(t))
    return a,Y,b,t,meta


def cached(folder,d,run):
    import json
    path=DIR/folder
    path.mkdir(exist_ok=True)
    cached=path/f'{d}.json'
    if cached.exists():
        return json.loads(cached.read_text())
    rows=run(d)
    tmp=cached.with_suffix('.part')
    tmp.write_text(json.dumps(rows,allow_nan=False))
    tmp.replace(cached)
    return rows


if __name__=='__main__':
    save([sample(d)[-1] for d in DEVELOPMENT],'17/scale_splits')
