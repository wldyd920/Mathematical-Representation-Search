"""Attach labels to previously published 18 supplemental predictions. No selection here."""
import sys
import numpy as np
import pandas as pd
from rehab_files18 import D
from rehab_audit18 import arrays,reports
from stability18 import TARGETS,CONTROL,SEEDS,decode,subsample
from measure18 import read,digest
from score18 import rd,labels_for,balanced
from sources import hashes
from lock18 import PHASE,verify
from tasks import save


def checked(stem):
    verify()
    for row in rd(stem+'_sha256').itertuples():
        assert hashes(PHASE/row.file)[0]==row.sha256
    return rd(stem+'_predictions')


def accuracy(p,y):
    assert p.shape==y.shape
    return float(100*np.mean(p==y))


def stability():
    data=checked('stability')
    assert len(data)==60 and set(data.dataset)==set(TARGETS)
    baseline=rd('leader_check').set_index('dataset')
    original=rd('predictions')
    rows=[];summary=[]
    for d in TARGETS:
        q=baseline.loc[d]
        y=read(d)[1]
        t,_=labels_for(d)
        source=original[original.dataset==d].sort_values('case')
        initial=source.mrs.to_numpy(np.int32)
        assert np.array_equal(initial,source[CONTROL])
        assert (initial==t).sum()==q.correct
        v=data[data.dataset==d].sort_values('seed')
        assert v.seed.tolist()==list(SEEDS)
        details=[]
        for row in v.itertuples():
            i=subsample(y,row.seed)
            assert digest(i)==row.index_hash and len(i)==row.train
            p=decode(row.pred,len(t),row.pred_hash)
            f=decode(row.fixed,len(t),row.fixed_hash)
            if row.recipe==CONTROL:
                assert np.array_equal(p,f)
            details.append(dict(dataset=d,seed=row.seed,selected=row.recipe,
                     n=row.train,basis=row.basis,test=len(t),hits=int((p==t).sum()),
                     fixed_hits=int((f==t).sum()),mrs=accuracy(p,t),fixed=accuracy(f,t),
                     paired=accuracy(p,t)-accuracy(f,t),change_vs_original=accuracy(p,t)-q.mrs,
                     versus_table=accuracy(p,t)-q.expanded,estimate=row.estimate,
                     changed_labels=int((p!=initial).sum()),mrs_only=int(((p==t)&(f!=t)).sum()),
                     fixed_only=int(((p!=t)&(f==t)).sum())))
        s=pd.DataFrame(details)
        rows+=details
        summary.append(dict(dataset=d,original=q.mrs,reference=q.expanded,train=s.n.iloc[0],
             basis=s.basis.iloc[0],test=len(t),original_hits=q.correct,choices=s.selected.nunique(),
             same_choice=(s.selected==q.selected).sum(),same_predictions=(s.changed_labels==0).sum(),
             mean=s.mrs.mean(),median=s.mrs.median(),minimum=s.mrs.min(),maximum=s.mrs.max(),
             min_hits=s.hits.min(),max_hits=s.hits.max(),average_change=s.change_vs_original.mean(),
             above=(s.versus_table>1.e-7).sum(),tie=(s.versus_table.abs()<=1.e-7).sum(),
             below=(s.versus_table< -1.e-7).sum(),fixed=s.fixed.mean(),difference=s.paired.mean(),
             better=(s.paired>0).sum(),equal=(s.paired==0).sum(),worse=(s.paired<0).sum()))
    a=save(rows,'18/stability_scores','%.14g')
    report=save(summary,'18/stability_summary','%.14g')
    print(a.groupby(['dataset','selected']).size().to_string())
    print(report.round(3).to_string(index=False))


def person_summary(diffs,reps=20000):
    a=pd.DataFrame(diffs)
    rng=np.random.default_rng(18054)
    assert a.subject.is_unique
    z=a.difference.to_numpy()
    assert len(z)>1 and np.isfinite(z).all()
    boot=np.zeros(reps)
    for _,g in a.groupby('fold'):
        v=g.difference.to_numpy()
        boot+=rng.choice(v,(reps,len(v))).sum(1)/len(z)
    lo,hi=np.quantile(boot,[.025,.975])
    without=(z.sum()-z)/(len(z)-1)
    return dict(n=len(z),mrs=a.mrs.mean(),other=a.other.mean(),personal_diff=z.mean(),lo=lo,hi=hi,
          omit_min=without.min(),omit_max=without.max(),wins=int((z>1.e-7).sum()),
          ties=int((np.abs(z)<=1.e-7).sum()),losses=int((z< -1.e-7).sum()))


def rehab():
    preds=checked('rehab')
    assert len(preds)==10 and not preds.duplicated(['fold','arm']).any()
    guide=rd('rehab_audit').iloc[0]
    assert guide.same_inputs_across_folds and guide.recordings==2432
    enable=bool(guide.valid_row_groups)
    reference=reports('accuracy');bref=reports('balanced_accuracy')
    results=[];personal={'patch':[],'fixed':[]};ordered=[]
    fold0=rd('test_comparison').set_index('dataset').loc[D]
    for k in range(5):
        x,y,v,t,s,w=arrays(k)
        methods=preds[preds.fold==k].set_index('arm')
        m=methods.loc['mrs'];r=methods.loc['patch']
        for row in [m,r]:
            assert row.train==len(y) and row.test==len(t)
            assert row.input_hash==digest(x) and row.training_hash==digest(y) and row.query_hash==digest(v)
        p=decode(m.pred,len(t),m.pred_hash)
        c=decode(m.fixed,len(t),m.fixed_hash)
        h=decode(r.pred,len(t),r.pred_hash)
        if m.reuse:
            assert k==0 and abs(accuracy(p,t)-fold0.mrs)<1.e-6
        details={}
        for name,b in [('mrs',p),('fixed',c),('patch',h)]:
            details.update({name:accuracy(b,t),name+'_correct':int((b==t).sum()),
                            name+'_balanced':balanced(b,t)})
            ordered.append(dict(fold=k,test=len(t),name=name,source='local',
                           accuracy=accuracy(b,t),balanced=balanced(b,t)))
        for name in reference.columns:
            acc=100*reference.loc[k,name]
            assert abs(len(t)*acc/100-round(len(t)*acc/100))<1.e-7
            ordered.append(dict(fold=k,test=len(t),name=name,source='Rehab-Pile-ensemble',
                               accuracy=acc,balanced=100*bref.loc[k,name]))
        results.append(dict(fold=k,n=len(t),train=len(y),choice=m.recipe,epoch=int(r.epoch),**details,
                vs_patch=accuracy(p,t)-accuracy(h,t),vs_fixed=accuracy(p,t)-accuracy(c,t),
                mrs_only=int(((p==t)&(h!=t)).sum()),patch_only=int(((p!=t)&(h==t)).sum())))
        if enable:
            for who in np.unique(w):
                assert who not in set(s)
                mask=w==who
                for label,b in [('fixed',c),('patch',h)]:
                    a_score=accuracy(p[mask],t[mask])
                    b_score=accuracy(b[mask],t[mask])
                    personal[label].append(dict(fold=k,subject=int(who),mrs=a_score,other=b_score,
                                                 difference=a_score-b_score))
    z=save(results,'18/rehab_scores','%.14g')
    a=save(ordered,'18/rehab_comparisons','%.14g')
    assert len(a)==60 and z.n.sum()==2432
    rows=[]
    for (name,src),q in a.groupby(['name','source']):
        b=q.sort_values('fold')
        assert b.fold.tolist()==list(range(5))
        v=b.accuracy.to_numpy()
        diff=z.mrs.to_numpy()-v
        rows.append(dict(source=src,method=name,original=v[0],mean=v.mean(),balanced=b.balanced.mean(),
               pooled=np.average(v,weights=b.test),mrs_minus_other=diff.mean(),nonzero_folds=v[1:].mean(),
               mrs_minus_other_1to4=diff[1:].mean(),mrs_wins=int((diff>1.e-7).sum()),
               draws=int((abs(diff)<=1.e-7).sum()),other_wins=int((diff<-1.e-7).sum())))
    report=save(pd.DataFrame(rows).sort_values('mean',ascending=False),'18/rehab_summary','%.14g')
    print(z.round(3).to_string(index=False))
    print(report.round(3).to_string(index=False))
    if enable:
        q=save([dict(other_method=key,**person_summary(entries)) for key,entries in personal.items()],
             '18/rehab_groups','%.14g')
        assert (q.n==guide.row_groups).all()
        print(q.round(3).to_string(index=False))
    else:
        print('No valid subject inference')


if __name__=='__main__':
    if sys.argv[1]=='stability':
        stability()
    elif sys.argv[1]=='rehab':
        rehab()
    else:
        raise ValueError(sys.argv[1])
