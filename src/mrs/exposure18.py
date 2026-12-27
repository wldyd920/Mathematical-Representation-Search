"""Compare official inputs against other tasks with the same shape. No target comparisons."""
from collections import defaultdict
import numpy as np
import pandas as pd
from estimator import load_params
from lock18 import verify
from tasks import cases,dev,digest,new,RES,save
from scale_tasks import indices
from score18 import rd
from stability18 import guarded


def shape(c,t):
    return min(c,24),16 if t<10 else min(t,2048)


def footprints(x):
    # Replicate the rounded projected inputs used in the main identity check.
    return cases(x)


def roles(d,g,par):
    train=set(par['fit_sources'])
    calibrate=set(par['cal_sources'])
    omitted=set(par['omitted'])
    assert sum(int(g in s) for s in (train,calibrate,omitted))==1,(d,g)
    return 'fit' if g in train else 'calibration' if g in calibrate else 'excluded'


def compare():
    verify()
    latest=rd('inputs').query('pool=="sealed"').set_index('dataset')
    probe=pd.read_csv(RES/'12/test_comparison.csv').set_index('dataset')
    earlier=pd.read_csv(RES/'17/scale_splits.csv').set_index('dataset')
    assert (len(latest),len(probe),len(earlier))==(30,34,150)
    par=load_params()
    buckets=defaultdict(list)
    group=set(latest.group)
    assert group.isdisjoint(set(par['fit_sources'])|set(par['cal_sources']))
    for d,row in latest.iterrows():
        buckets[row.seen_channels,row.seen_length].append((d,'new18'))
    for d,row in probe.iterrows():
        buckets[shape(row.channels,row.length)].append((d,'prior12'))
    for d,row in earlier.iterrows():
        buckets[row.channels,row.steps].append((d,roles(d,row.group,par)))
    report=[];summary=[]
    for dims,items in sorted(buckets.items()):
        primary=[d for d,m in items if m=='new18']
        if not primary or len(items)==1:
            continue
        views={}
        for d,role in items:
            if d in earlier.index:
                x,y=dev(d)
                i,j,_=indices(x,y)
                r=earlier.loc[d]
                assert digest(x[i])==r.xhash and digest(x[j])==r.vhash
                assert x.shape[1:]==dims
                ids=footprints(x)
                views[d]={'development_train':ids[i],'development_validation':ids[j],
                          'other_training_rows':np.delete(ids,np.r_[i,j])}
                del x
            else:
                views[d]={}
                for part in ['TRAIN','TEST']:
                    x=new(d,part)[0]
                    assert x.shape[1:]==dims
                    if d in latest.index:
                        key='xhash' if part=='TRAIN' else 'vhash'
                        assert digest(x)==latest.loc[d,key]
                    views[d][part]=footprints(x)
                    del x
        for d in primary:
            for other,role in items:
                if d==other:
                    continue
                for part,ids in views[other].items():
                    for subset,query in views[d].items():
                        hits=np.isin(query,ids)
                        report.append(dict(dataset=d,partition=subset,n=len(query),other=other,
                                  other_role=role,other_partition=part,other_n=len(ids),
                                  matching_rows=hits.sum(),unique_matches=len(set(query[hits]))))
    a=save(report,'18/exposure_pairs')
    for d,r in latest.iterrows():
        assert shape(r.channels,r.length)==(r.seen_channels,r.seen_length)
        for p in ('TRAIN','TEST'):
            q=a[(a.dataset==d)&(a.partition==p)]
            row=dict(dataset=d,partition=p,channels=r.seen_channels,length=r.seen_length,
                     compared_datasets=q.other.nunique(),comparisons=len(q))
            for role in ['fit','calibration','excluded','prior12','new18']:
                row[role+'_hits']=q.loc[q.other_role==role,'matching_rows'].sum()
            summary.append(row)
    z=save(summary,'18/exposures')
    print('Distinct tasks checked by shape',len(earlier)+len(latest)+len(probe))
    print('Case-level table rows',len(a),'for',a.dataset.nunique(),'new tasks with shape peers')
    print(a[a.matching_rows>0].to_string(index=False))
    print(z.filter(like='_hits').sum())


if __name__=='__main__':
    import sys
    if 'worker' in sys.argv:
        compare()
    else:
        guarded(__file__)
