"""Post-score exact partial-window check, unprojected data, no new fits."""
from shared import np,save,table,digest
from panel25 import hashes,splits,DATASET_SEED
from refit25 import decode
from mrs25 import prepared
from verify25 import all_locked
from collections import defaultdict

D='BIDMC32HR_disc'


def longest(x,q):
    # The entire candidate alignment must match, not just the 96-value search key.
    n=x.shape[-1]
    assert q.shape[1:]==x.shape[1:]==(2,4000)
    out=np.zeros(len(q),int)
    for offset in [125*j for j in range(1,25)]:
        for a,b in ((x[:,:,offset:],q[:,:,:-offset]),(x[:,:,:-offset],q[:,:,offset:])):
            candidates=defaultdict(list)
            for i,z in enumerate(a):
                candidates[z[:,:96].tobytes()].append(i)
            for j in np.flatnonzero(out==0):
                z=b[j]
                matches=candidates.get(z[:,:96].tobytes(),[])
                if matches and np.all(np.ptp(z,axis=1)>0):
                    if any(np.array_equal(z,a[i]) for i in matches):
                        out[j]=n-offset
    return out


def summarize(split,x,q):
    common=longest(x,q)
    return dict(split=split,train=len(x),query=len(q),match8=int((common>=1000).sum()),
         match16=int((common>=2000).sum()),match24=int((common>=3000).sum()),
         median_overlap_seconds=np.median(common)/125,maximum_seconds=common.max()/125)


def check():
    all_locked()
    x,names=decode(D,'TRAIN')
    q,_=decode(D,'TEST')
    for arr in (x,q):
        assert np.isfinite(arr).all()
        arr[arr==0]=0
    _,y=np.unique(names,return_inverse=True)
    keys=hashes(prepared(x))
    inner=table('25/'+D+'/inner')
    rows=[]
    for r in range(3):
        i,j=splits(y,keys,DATASET_SEED+r)
        held=inner[inner.repeat==r]
        assert len(held) and held.train_hash.eq(digest(i.astype('<i8').tobytes())).all()
        assert held.validation_hash.eq(digest(j.astype('<i8').tobytes())).all()
        rows.append(summarize('inner_'+str(r),x[i],x[j]))
    rows.append(summarize('official',x,q))
    print(save('25/window_overlap',rows).to_string(index=False))


if __name__=='__main__':
    check()
