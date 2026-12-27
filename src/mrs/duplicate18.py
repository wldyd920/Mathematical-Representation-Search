"""Post-lock audit of data identity before and after the declared input projection."""
from collections import Counter,defaultdict
import hashlib
import numpy as np
import pandas as pd
from tasks import _path,save
from score18 import rd,CONTROLS
from stats_mrs import contrast
from lock18 import verify


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).digest()


def scan(d,part,expected):
    started=False
    records=[]
    with _path('sealed',d,part).open('rb') as stream:
        for raw in stream:
            line=raw.strip()
            if not line or line.startswith(b'#'):
                continue
            if not started:
                started=line.lower().startswith(b'@data')
                continue
            values,label=line.rsplit(b':',1)
            standard=values.replace(b':',b',').replace(b'?',b'nan')
            vec=np.fromstring(standard,dtype=np.float64,sep=',')
            x=vec.reshape(expected.channels,expected.length)
            assert values.count(b':')+1==expected.channels
            # Reconstruct the active input without calling the main model loader.
            channels=np.linspace(0,len(x)-1,min(24,len(x)),dtype=int)
            y=x[channels].copy()
            for j in np.flatnonzero(~np.isfinite(y).all(axis=1)):
                ok=np.flatnonzero(np.isfinite(y[j]))
                y[j]=np.interp(np.arange(y.shape[1]),ok,y[j,ok]) if len(ok) else 0.
            if y.shape[1]>2048:
                y=y[:,np.linspace(0,y.shape[1]-1,2048,dtype=int)]
            if y.shape[1]<10:
                ind=np.arange(y.shape[1])
                y=np.vstack([np.interp(np.linspace(0,ind[-1],16),ind,r) for r in y])
            assert y.shape==(expected.seen_channels,expected.seen_length)
            view=fingerprint(np.round(y,7))
            exact=fingerprint(y)
            x[x==0]=0.
            x[np.isnan(x)]=np.nan
            full=fingerprint(x)
            temp=np.round(x,7)
            temp[temp==0]=0.
            records.append((full,fingerprint(temp),exact,view,label.decode('latin1').strip().lower()))
    assert started and len(records)==getattr(expected,part.lower())
    return records


def pairs(train,test):
    hits=[];unique=[]
    for k in range(4):
        fit={row[k] for row in train}
        hits.append(np.array([row[k] in fit for row in test]))
        unique.append(len({row[k] for row in test}))
    labels=defaultdict(set);examples=defaultdict(list)
    for j,r in enumerate(train):
        examples[r[3]].append(j)
        labels[r[3]].add(r[4])
    details=[]
    for i,r in enumerate(test):
        if hits[3][i] or hits[0][i]:
            group=examples[r[3]]
            details.append(dict(case=i,fit_rows=len(group),exact_raw=hits[0][i],
                     rounded_raw=hits[1][i],exact_projected=hits[2][i],rounded_projected=hits[3][i],
                     projected_train_ids=' '.join(map(str,group)),
                     label_among_matches=r[4] in labels[r[3]],
                     contradictory_match=bool(labels[r[3]]-{r[4]})))
    return hits,unique,details


def weighted(hit,test,keep):
    count=Counter(row[3] for row,include in zip(test,keep) if include)
    if not count:
        return np.nan
    return 100*sum(float(h)/count[r[3]] for h,r,k in zip(hit,test,keep) if k)/len(count)


def masked(hit,keep):
    return 100*float(np.mean(hit[keep])) if keep.any() else np.nan


def analyze():
    verify()
    data=rd('predictions')
    q=rd('test_comparison')
    from check_blocks18 import verify as preflight
    _,aux,_,same=preflight()
    assert same
    material=[];overlap=[];changes=[]
    for r in q[q.pool=='sealed'].itertuples():
        d=r.dataset
        train=scan(d,'TRAIN',r)
        test=scan(d,'TEST',r)
        hits,nt,rows=pairs(train,test)
        raw,rounded,exact,model=hits
        statements=[dict(dataset=d,**v) for v in rows]
        overlap.extend(statements)
        label=sorted({x[-1] for x in train})
        y=np.array([label.index(z[-1]) for z in test])
        obs=data[data.dataset==d].sort_values('case').copy()
        assert np.array_equal(obs.overlap.values,model.astype(int)),d
        assert nt[3]==r.unique_test and model.sum()==r.overlap
        unexposed=~model
        left=len({u[3] for u,k in zip(test,unexposed) if k})
        mat=dict(dataset=d,group=r.group,n_train=len(train),n_test=len(test),
             equal_raw=int(raw.sum()),rounded_raw=int(rounded.sum()),exact_input=int(exact.sum()),
             rounded_input=int(model.sum()),only_after_projection=int((model&~rounded).sum()),
             only_after_rounding=int((model&~exact).sum()),raw_only=int((raw&~model).sum()),
             labels_all_conflict=sum(not z['label_among_matches'] and z['rounded_projected'] for z in rows),
             labels_any_conflict=sum(z['contradictory_match'] for z in rows),
             test_redundant_full=len(test)-nt[0],test_redundant_input=len(test)-nt[3],
             clean_n=int(unexposed.sum()),distinct_clean_n=left,
             channels=r.channels,length=r.length,used_channels=r.seen_channels,used_length=r.seen_length)
        material.append(mat)
        extra=aux[aux.dataset==d].sort_values('case')
        if len(extra):
            assert np.array_equal(obs.case.values,extra.case.values)
            obs['mrh_storage']=extra.storage.values
            obs['mrh_all']=extra.preferred.values
        for k in ['mrs',*CONTROLS,'mrh_storage','mrh_all']:
            if k not in obs or obs[k].isna().any():
                continue
            correct=obs[k].to_numpy()==y
            row=dict(dataset=d,group=r.group,method=k,original=100*correct.mean(),
                     no_raw=masked(correct,~raw),no_projected=masked(correct,unexposed),
                     distinct=weighted(correct,test,unexposed),
                     seen=masked(correct,model),seen_n=int(model.sum()),seen_correct=int(correct[model].sum()))
            if k not in ('mrh_storage','mrh_all'):
                assert abs(row['original']-getattr(r,k))<1.e-7
                np.testing.assert_allclose(row['no_projected'],getattr(r,k+'_clean'),atol=1.e-7,equal_nan=True)
            changes.append(row)
        print(d,'train-test',len(rows),'exact full',mat['equal_raw'],'post-projection-only',
              mat['only_after_projection'],flush=True)
    a=save(material,'18/identity')
    save(overlap,'18/identity_matches')
    b=save(changes,'18/identity_measures','%.14g')
    out=[]
    clean=a.loc[a.rounded_input==0,'dataset']
    for col in ['original','no_raw','no_projected','distinct','no_affected_task']:
        x=b if col!='no_affected_task' else b[b.dataset.isin(clean)]
        key=col if col!='no_affected_task' else 'original'
        pivot=x.pivot(index=['dataset','group'],columns='method',values=key).reset_index()
        for k in [*CONTROLS,'mrh_storage','mrh_all']:
            if k in pivot:
                z=pivot.dropna(subset=['mrs',k])
                if len(z):
                    out.append(dict(view=col,mrs=z.mrs.mean(),other=z[k].mean(),**contrast(z,'mrs',k)))
    v=save(out,'18/identity_summary','%.14g')
    print(a[['n_test','equal_raw','rounded_input','only_after_projection','only_after_rounding',
             'labels_any_conflict','labels_all_conflict']].sum())
    print(v[v.right=='mrh_all'][['view','groups','mrs','other','group_mean']].round(3).to_string(index=False))


if __name__=='__main__':
    analyze()
