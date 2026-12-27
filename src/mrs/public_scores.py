"""Match by exact task, partition index and attainable integer counts."""
from sources import CACHE, RES, hashes
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests

REF=CACHE/'refs'
REF.mkdir(exist_ok=True)


def load(row):
    file=REF/(row.collection+'-'+row.method+'.csv')
    if not file.exists():
        r=requests.get(row.url,timeout=60)
        r.raise_for_status()
        import hashlib
        if hashlib.sha256(r.content).hexdigest()!=row.sha256:
            raise ValueError('reference hash')
        file.write_bytes(r.content)
    assert hashes(file)[0]==row.sha256
    f=pd.read_csv(file,index_col=0)
    assert '0' in f and f.index.is_unique
    return (row.collection,row.method),f


def references():
    src=pd.read_csv(RES/'references.csv')
    assert not src.duplicated(['collection','method']).any()
    with ThreadPoolExecutor(3) as ex:
        return dict(ex.map(load,src.itertuples()))


def public(refs,name,channels,n,folds=1):
    out=[]
    scope='uv' if channels==1 else 'mv'
    plain=name.removesuffix('_nmv').removesuffix('_eq')
    for (collection,method),df in refs.items():
        if scope!=collection:
            continue
        d=name if name in df.index else plain
        if d not in df.index:
            continue
        source=df.loc[d]
        vals=source.reindex([str(i) for i in range(folds)]).to_numpy(float)
        if np.isnan(vals).all():
            continue
        status='direct' if name==d else 'alias'
        if not np.isfinite(vals).all():
            status='partial'
        elif np.max(abs(vals*n-np.rint(vals*n)))>1.e-4 or vals.min()<-1.e-8 or vals.max()>1+1.e-8:
            status='check-split'
        elif name=='BenzeneConcentration_disc_nmv':
            # Different Zenodo versions have different file sizes; no version equivalence assumed.
            status='check-version'
        out.append(dict(dataset=name,source=d,series=scope,method=method,status=status,
                        folds=int(np.isfinite(vals).sum()),accuracy=100*np.nanmean(vals)))
    return pd.DataFrame(out,columns=['dataset','source','series','method','status','folds','accuracy'])


def best(ref):
    z=ref[ref.status=='direct']
    v=z.accuracy.max()
    return dict(public_n=len(z),best=v,leaders='|'.join(sorted(z.loc[(z.accuracy-v).abs()<1.e-6,'method'])),
                other_rows=len(ref)-len(z))
