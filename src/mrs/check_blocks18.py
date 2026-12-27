"""Final availability sensitivity with a score-blind order and an all-row agreement test."""
import sys
import numpy as np
import pandas as pd
from tasks import ROOT,save,digest
from sources import hashes
from lock18 import PHASE
from score18 import rd,labels_for,balanced
from check_storage18 import verify as storage_check
from stats_mrs import contrast

ORDER=('original','batch','storage','block')


def verify():
    history=storage_check()
    manifest=rd('block_sha256')
    assert set(manifest.file)=={'src/mrs/block18.py','block_predictions.csv','block_log.csv','block_checks.csv'}
    for r in manifest.itertuples():
        f=(ROOT if r.file.startswith('src/') else PHASE)/r.file
        assert hashes(f)[0]==r.sha256
    info=rd('inputs').set_index('dataset')
    observations=rd('commitments')
    ordinary=observations.query('method=="mrh" and not limited and repetition==0')
    table=rd('block_log')
    assert table.dataset.is_unique and set(table.dataset)==set(info.index[info.train>1536])
    logs={tag:f.set_index('dataset') for tag,f in [('original',ordinary),('batch',rd('batch_log')),
                      ('storage',rd('storage_log')),('block',table)]}
    cases=rd('predictions')[['dataset','case','mrs','mrh']].rename(columns={'mrh':'original'})
    for name,key in [('batch','mrh_batch'),('storage','mrh_storage'),('block','mrh_blocks')]:
        x=rd(name+'_predictions').rename(columns={key:name})
        assert set(x.dataset)==set(logs[name].query('step=="done"').index)
        assert not x.duplicated(['dataset','case']).any()
        assert x[name].notna().all()
        counts=x.groupby('dataset').size()
        assert (counts==info.loc[counts.index,'test']).all()
        cases=cases.merge(x,on=['dataset','case'],how='left',validate='1:1')
    causes=[];checks=[]
    for d,t in cases.groupby('dataset',sort=False):
        meta=info.loc[d]
        assert np.array_equal(t.case,np.arange(meta.test))
        chosen=None
        for name in ORDER:
            v=t[name]
            if v.isna().all():
                continue
            assert v.notna().all()
            a=logs[name].loc[d]
            assert (v>=0).all() and (v<meta.classes).all() and digest(v.to_numpy(np.int32))==a.hash
            assert a.xhash==meta.xhash and a.vhash==meta.vhash
            if name in ('storage','block'):
                assert a.yhash==meta.yhash and a.train==meta.train
            if name=='block':
                for prev in ORDER[:-1]:
                    if t[prev].isna().all():
                        continue
                    reference=logs[prev].loc[d]
                    same=abs(a.alpha-reference.alpha)<1.e-10
                    count=int((t[prev]==v).sum())
                    assert count==a[prev+'_matches'] and str(same)==str(a[prev+'_same_alpha'])
                    checks.append(dict(dataset=d,pool=meta.pool,reference=prev,match=count,n=len(v),
                               agreement=count/len(v),same_alpha=same,alpha=a.alpha,alpha_reference=reference.alpha))
            if not chosen:
                chosen=name
        causes.append(dict(dataset=d,pool=meta.pool,group=meta.group,train=meta.train,test=meta.test,
                     reference=chosen or 'unavailable'))
    agreement=pd.DataFrame(checks)
    valid=(history.same_alpha.all() and agreement.same_alpha.all() and
           (history.match==history.n).all() and (agreement.match==agreement.n).all())
    source=pd.DataFrame(causes)
    cases['preferred']=cases.loc[:,list(ORDER)].bfill(axis=1).iloc[:,0]
    print(agreement.groupby('reference')[['match','n','same_alpha']].sum().to_string())
    print('all observed overlaps identical',valid)
    print(source.groupby(['pool','reference']).size())
    return source,cases,agreement,valid


def run():
    choice,cases,checks,valid=verify()
    save(checks,'18/block_agreement','%.14g')
    save(choice,'18/availability')
    if not valid:
        raise ValueError('Do not pool different implementations. Report each separately.')
    records=[]
    for r in choice.itertuples():
        if r.reference=='unavailable':
            continue
        y,labels=labels_for(r.dataset)
        z=cases[cases.dataset==r.dataset]
        pred=z.preferred.to_numpy(np.int32)
        other=pred==y
        chosen=z.mrs.to_numpy()==y
        assert np.array_equal(z[r.reference].to_numpy(),pred)
        m=chosen.mean()*100
        v=other.mean()*100
        records.append(dict(dataset=r.dataset,group=r.group,pool=r.pool,train=r.train,test=len(y),
             reference=r.reference,correct=int(other.sum()),mrs_correct=int(chosen.sum()),mrs=m,mrh=v,difference=m-v,
             mrs_only=int((chosen&~other).sum()),mrh_only=int((other&~chosen).sum()),both=int((other&chosen).sum()),
             neither=int((~chosen&~other).sum()),balanced=balanced(pred,y),mrs_balanced=balanced(z.mrs.to_numpy(),y)))
    scores=save(records,'18/available_scores','%.14g')
    g=scores[scores.pool=='sealed']
    out=[]
    parts={'all':g,'original':g[g.reference=='original'],'missing':g[g.reference!='original'],
           'small':g[g.train<=1536],'large':g[g.train>1536],'storage_or_block':g[g.reference.isin(['storage','block'])]}
    for name,m in parts.items():
        for a,b in [('mrs','mrh'),('mrs_balanced','balanced')]:
            if len(m):
                stats=contrast(m,a,b)
                out.append(dict(scope=name,mrs=m[a].mean(),control=m[b].mean(),
                       relative_pct=100*(m[a].mean()/m[b].mean()-1),**stats))
    v=save(out,'18/available_summary','%.14g')
    print(v[v.left=='mrs'][['scope','datasets','mrs','control','group_mean','low','high']].round(3).to_string(index=False))


if __name__=='__main__':
    if 'score' in sys.argv:
        run()
    else:
        verify()
