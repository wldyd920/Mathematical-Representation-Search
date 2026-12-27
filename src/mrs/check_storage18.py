"""Verify the full storage-only MR-Hydra panel, then (separate request) score it."""
import sys
import numpy as np
import pandas as pd
from tasks import ROOT,save,digest
from sources import hashes
from lock18 import PHASE,verify as verify_main
from batch18 import verify as verify_batch
from score18 import rd,labels_for,balanced
from stats_mrs import contrast


def verify():
    verify_main()
    verify_batch()
    f=rd('storage_sha256')
    assert set(f.file)=={'src/mrs/storage18.py','storage_predictions.csv','storage_log.csv','storage_checks.csv'}
    for r in f.itertuples():
        p=(ROOT if r.file.startswith('src/') else PHASE)/r.file
        assert hashes(p)[0]==r.sha256
    primary=rd('inputs').set_index('dataset')
    runs=rd('commitments')
    main=rd('predictions')
    batch=rd('batch_predictions')
    alt=rd('batch_log')
    data=rd('storage_predictions')
    entries=rd('storage_log')
    assert set(entries.dataset)==set(primary.index) and entries.dataset.is_unique
    assert set(data.dataset)==set(entries[entries.step=='done'].dataset)
    assert not data.duplicated(['dataset','case']).any()
    audit=[]
    for r in entries[entries.step=='done'].itertuples():
        d=r.dataset
        i=primary.loc[d]
        x=data[data.dataset==d]
        assert np.array_equal(x.case.to_numpy(),np.arange(i.test))
        assert all(getattr(r,k)==i[k] for k in ['pool','group','train','test','xhash','yhash','vhash'])
        p=x.mrh_storage.to_numpy(np.int32)
        assert digest(p)==r.hash and p.min()>=0 and p.max()<i.classes
        assert r.script==f.loc[f.file=='src/mrs/storage18.py','sha256'].item()
        original=main[main.dataset==d].mrh
        supplemental=batch[batch.dataset==d].mrh_batch
        matched=[]
        for key,other in [('original',original),('batch',supplemental)]:
            if not len(other) or other.isna().all():
                assert pd.isna(getattr(r,key+'_matches'))
                continue
            assert len(other)==len(p) and not other.isna().any()
            eq=(other.to_numpy()==p).sum()
            assert eq==getattr(r,key+'_matches')
            if key=='original':
                a=runs[(runs.dataset==d)&(~runs.limited)&(runs.method=='mrh')].alpha
            else:
                a=alt.loc[alt.dataset==d,'alpha']
            assert a.nunique()==1
            agree=bool(abs(a.iloc[0]-r.alpha)<1.e-10)
            assert str(getattr(r,key+'_same_alpha'))==str(agree)
            matched.append(dict(dataset=d,pool=i.pool,reference=key,match=int(eq),n=len(p),
                  agreement=eq/len(p),alpha=r.alpha,alpha_reference=a.iloc[0],same_alpha=agree))
        audit.extend(matched)
    v=pd.DataFrame(audit)
    print('storage runs',len(entries),'complete',data.dataset.nunique())
    print(v.groupby('reference')[['match','n','same_alpha']].sum().to_string())
    return v


def score():
    audit=verify()
    save(audit,'18/storage_agreement','%.14g')
    data=rd('storage_predictions')
    log=rd('storage_log').set_index('dataset')
    main=rd('test_comparison')
    f=rd('predictions')
    rows=[]
    for m in main.itertuples():
        d=m.dataset
        a=log.loc[d]
        if a.step!='done':
            continue
        p=data[data.dataset==d].mrh_storage.to_numpy(np.int32)
        t,_=labels_for(d)
        assert len(t)==len(p)
        pred=f[f.dataset==d].mrs.to_numpy(np.int32)
        assert float(np.count_nonzero(pred==t))==m.mrs_correct
        k=p==t
        n=int(k.sum())
        acc=100*n/len(t)
        baseline='original' if np.isfinite(m.mrh) else (
                    'batch' if d in set(audit.dataset) else 'no_earlier_reference')
        rows.append(dict(dataset=d,pool=m.pool,group=m.group,train=m.train,test=m.test,
              paired_with=baseline,alpha=a.alpha,original=m.mrh,mrs=m.mrs,replay=acc,
              accuracy_difference=m.mrs-acc,correct=n,balanced=balanced(p,t),mrs_balanced=m.mrs_balanced,
              mrs_only=int(((pred==t)&~k).sum()),replay_only=int(((pred!=t)&k).sum()),
              mrs_s=m.mrs_s,replay_s=a.total_s,storage_mib=a.sampled_mib,mrs_increment=m.mrs_mb,
              replay_increment=a.increment_mib))
    all_data=save(rows,'18/storage_scores','%.14g')
    s=all_data[all_data.pool=='sealed']
    summaries=[]
    for label,z in [('all',s),('original',s[s.original.notna()]),('missing_original',s[s.original.isna()]),
                    ('previous_batch',s[s.paired_with=='batch']),
                    ('six_large',s[s.paired_with=='no_earlier_reference']),
                    ('without_projection',s[s.train<=1536]),('projected',s[s.train>1536])]:
        if not len(z):
            continue
        for x,y in [('mrs','replay'),('mrs_balanced','balanced')]:
            summaries.append(dict(scope=label,mrs=z[x].mean(),reference=z[y].mean(),**contrast(z,x,y)))
    out=save(summaries,'18/storage_summary','%.14g')
    print(out[out.left=='mrs'][['scope','datasets','mrs','reference','group_mean','low','high']].round(3).to_string(index=False))


if __name__=='__main__':
    if 'score' in sys.argv:
        score()
    else:
        verify()
