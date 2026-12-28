"""Independent audit of 14*30 split pairs and exploratory exact-duplicate sensitivity.

Read the archive and public predictions. No model, feature pipeline, split builder,
or main scorer is imported. No benchmark method can be re-scored on a reduced test
subset from its accuracy alone.
"""
import hashlib
import sys
import numpy as np
import pandas as pd
from aeon.benchmarking.resampling import stratified_resample_data, stratified_resample_data_indices
from check18 import csv,near,OUT,DATA,RESULT,signed


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as file:
        for chunk in iter(lambda:file.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()


def arrhash(x):
    x=np.ascontiguousarray(x)
    h=hashlib.sha256(str((x.shape,x.dtype.str)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def raw_rows(d,part,row):
    f=d+'_'+part+'.ts'
    keys=pd.read_csv(RESULT/'sealed_files.csv').set_index('file')
    h=hashlib.sha256()
    started=False
    labels=[]
    digests=[]
    with (DATA/f).open('rb') as handle:
        for line in handle:
            h.update(line)
            line=line.strip()
            if not line or line.startswith(b'#'):
                continue
            if not started:
                started=line.lower().startswith(b'@data')
                continue
            values,_,target=line.rpartition(b':')
            assert values.count(b':')+1==row.channels and target
            raw=values.replace(b'?',b'nan').replace(b':',b',')
            x=np.fromstring(raw,sep=',',dtype='<f8')
            assert len(x)==row.length*row.channels
            x[x==0]=0.
            x[np.isnan(x)]=np.nan
            digests.append(hashlib.sha256(x.tobytes()).hexdigest())
            labels.append(target.decode('latin1').lower().strip())
    assert h.hexdigest()==keys.at[f,'sha256'] and len(labels)==row[part.lower()]
    return labels,digests


def published():
    root=DATA/'refs'
    a=pd.read_csv(RESULT/'references.csv')
    f=root/'uv-TIGER.csv'
    assert sha(f)==a.query('method=="TIGER" and collection=="uv"').iloc[0].sha256
    t=pd.read_csv(f,index_col=0)
    g=root/'official18-TS-ICL-v2-UEA.csv'
    assert sha(g)==csv('supplement_sources').set_index('source').at['TS-ICL-v2-UEA','sha256']
    s=pd.read_csv(g).set_index(['dataset','resample'])
    return t,s


def counts(n,value):
    v=round(value*n)
    assert 0<=v<=n and abs(v/n-value)<=5.0001e-7 and n*5.0001e-7<.5
    return v


def masks(keys,train,test):
    seen=set(keys[train])
    return np.array([key not in seen for key in keys[test]])


def main():
    for item in csv('repeat_sha256').itertuples():
        assert sha(OUT/item.file)==item.sha256
    archive=csv('inputs').set_index('dataset')
    index=csv('fold_files').set_index(['dataset','resample'])
    orig=csv('identity').set_index('dataset')
    pred=csv('repeat_predictions').set_index(['dataset','resample']).sort_index()
    report=csv('repeats').query('primary').set_index(['dataset','resample']).sort_index()
    means=csv('repeat_means').query('primary').set_index('dataset')
    assert len(means)==14 and len(pred)==len(report)==420 and pred.index.is_unique
    assert report.index.equals(pred.index) and set(pred.index.get_level_values(0))==set(means.index)
    tiger,ts=published()
    logs=[]
    for d,r in means.iterrows():
        meta=archive.loc[d]
        n,m=int(meta.train),int(meta.test)
        a,x=raw_rows(d,'TRAIN',meta)
        b,z=raw_rows(d,'TEST',meta)
        _,y=np.unique(a+b,return_inverse=True)
        keys=np.array(x+z)
        assert len(set(y[:n]))==meta.classes
        single=r.kind=='UCR'
        assert (r.reference=='TIGER' if single else r.reference=='TS-ICL-v2-auto_cov')
        for k in range(30):
            p=pred.loc[(d,k)]
            s=report.loc[(d,k)]
            if k:
                u,v=stratified_resample_data_indices(y[:n],y[n:],random_state=k)
                u,v=np.asarray(u,dtype=np.int64),np.asarray(v,dtype=np.int64)
                if single:
                    v.sort()
                else:
                    # TS-ICL v2 uses the high-level aeon wrapper on column-vector
                    # row numbers and string labels. Check it against the index API.
                    it,_,ie,_=stratified_resample_data(np.arange(n)[:,None],np.asarray(a),
                         np.arange(n,n+m)[:,None],np.asarray(b),random_state=k)
                    assert np.array_equal(it.ravel(),u) and np.array_equal(ie.ravel(),v)
            else:
                u=np.arange(n,dtype=np.int64)
                v=np.arange(n,n+m,dtype=np.int64)
            if single:
                row=index.loc[(d,k)]
                file=DATA/'tiger-indices'/row.file
                assert sha(file)==row.sha256
                assert np.array_equal(np.loadtxt(file,dtype=np.int64).flatten(),u)
                other=tiger.at[row.reference,str(k)]
            else:
                other=ts.at[(d,k),'auto_cov']
            assert len(u)==n and len(v)==m and np.array_equal(np.sort(np.r_[u,v]),np.arange(n+m))
            assert arrhash(u)==p.train_hash and arrhash(v)==p.test_hash
            q=np.array(p.predictions.split(),dtype=np.int32)
            assert len(q)==m and arrhash(q)==p.hash
            assert q.min()>=0 and q.max()<meta.classes
            keep=masks(keys,u,v)
            if not k:
                assert (~keep).sum()==orig.at[d,'equal_raw']
            hit=q==y[v]
            refhits=counts(m,other)
            near([s.hits,s.mrs,s.external,s.gap],[hit.sum(),100*hit.mean(),100*refhits/m,
                  100*(int(hit.sum())-refhits)/m])
            assert keep.any()
            logs.append(dict(dataset=d,group=r.group,kind=r.kind,resample=k,n=m,hits=hit.sum(),
                     exact_overlap=(~keep).sum(),kept=keep.sum(),clean_hits=hit[keep].sum(),
                     original=100*hit.mean(),clean=100*hit[keep].mean(),
                     difference=100*(hit[keep].mean()-hit.mean())))
        g=report.loc[d].sort_index()
        near([r.mrs,r.reference_mean,r.delta,r.no_original,r['median'],r.minimum,r.maximum],
             [g.mrs.mean(),g.external.mean(),g.gap.mean(),g.iloc[1:].gap.mean(),
              g.gap.median(),g.gap.min(),g.gap.max()])
        print('verified',d,flush=True)
    for q in csv('repeat_summary').itertuples():
        a=means[means.kind==q.kind]
        if q.scope=='same_name':
            a=a[~a.index.isin(['MelbournePedestrian_nmv','PLAID_eq'])]
        a=a.sort_values('group')
        assert len(a)==a.group.nunique()==q.groups
        w=a.original_gap if q.version=='original' else a.delta
        u=w.values
        ids=np.random.default_rng(1209).integers(len(u),size=(10000,len(u)))
        lo,hi=np.percentile(u[ids].mean(1),[2.5,97.5])
        wins,losses,p=signed(u)
        near([u.mean(),lo,hi,wins,losses,p],[q.group_mean,q.low,q.high,q.group_wins,q.group_losses,q.sign_p])
    z=pd.DataFrame(logs)
    summary=z.groupby(['dataset','kind'],sort=False).agg(
        splits=('n','size'),test=('n','first'),overlap_mean=('exact_overlap','mean'),
        minimum=('exact_overlap','min'),maximum=('exact_overlap','max'),
        original=('original','mean'),clean=('clean','mean'),difference=('difference','mean')).reset_index()
    for k,b in [('repeat_identity',z),('repeat_clean',summary)]:
        b.to_csv(OUT/(k+'.csv'),index=False,float_format='%.14g',lineterminator='\n')
    print('420 pairs and source intervals verified',int(z.n.sum()),'predictions including repeats')
    print(summary[summary.maximum>0].round(3).to_string(index=False))


def test():
    t=np.array(['a','b','a','c'])
    assert masks(t,[0,1],[2,3]).tolist()==[False,True]
    assert counts(131,.992366)==130
    assert len(arrhash(t))==64
    assert len(published())==2
    print('Audit checks OK')


if __name__=='__main__':
    test() if 'test' in sys.argv else main()
