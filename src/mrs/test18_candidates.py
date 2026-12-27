"""Synthetic subject grouping and sensitivity checks. Never load the scored tables."""
from contextlib import redirect_stdout
from unittest.mock import patch
import io
import numpy as np
import pandas as pd
import candidates_scores18 as cs
from stability18 import subsample,encode,CONTROL,digest,SEEDS,TARGETS


def compare():
    changes=cs.TARGETS
    y=np.arange(64)%3
    t=np.arange(18)%3
    p=t.astype(np.int32)
    f=(p+1)%3
    records=[]
    for d in changes:
        for k in SEEDS:
            i=subsample(y,k)
            records.append(dict(dataset=d,recipe='base_R',seed=k,index_hash=digest(i),train=len(i),basis=len(i),
                 pred=encode(p),fixed=encode(f),pred_hash=digest(p),fixed_hash=digest(f),estimate=54.))
    store={}
    def put(frame,name,fmt):
        store[name]=pd.DataFrame(frame)
        return store[name]
    q={'leader_check':pd.DataFrame([dict(dataset=d,correct=18,expanded=90.,mrs=100.,selected=CONTROL)
                                     for d in changes]),
       'predictions':pd.DataFrame([dict(dataset=d,case=j,mrs=k,wide_radial_C=k)
                                    for d in changes for j,k in enumerate(t)])}
    with patch.multiple(cs,rd=q.get,checked=lambda _:pd.DataFrame(records),read=lambda d:(None,y),
                     labels_for=lambda d:(t,None),save=put),redirect_stdout(io.StringIO()):
        cs.stability()
    a=store['18/stability_summary']
    assert (a.above==20).all() and (a.difference==100).all() and (a.fixed==0).all()
    assert (a.same_choice==0).all() and (a.min_hits==18).all()


def groups():
    # One person accounts for almost all rows per fold. Weight both people equally.
    store={};data={};rows=[]
    for k in range(5):
        n=480 if k else 512
        y=np.arange(20)%5;t=np.arange(n)%5
        w=np.r_[k*2,np.repeat(k*2+1,n-1)]
        x=np.zeros((len(y),2,4))
        v=np.ones((n,2,4))
        s=np.resize(np.setdiff1d(np.arange(10),np.unique(w)),len(y))
        data[k]=(x,y,v,t,s,w)
        meta=dict(fold=k,train=len(y),test=len(t),input_hash=digest(x),
                  training_hash=digest(y),query_hash=digest(v))
        p=t.astype(np.int32)
        f=p.copy()
        b=p.copy(); b[0]=(b[0]+1)%5
        rows.append(dict(**meta,arm='mrs',recipe=CONTROL,reuse=k==0,pred=encode(p),fixed=encode(f),
                         pred_hash=digest(p),fixed_hash=digest(f)))
        rows.append(dict(**meta,arm='patch',pred=encode(b),pred_hash=digest(b),epoch=2))
    def put(frame,name,fmt):
        store[name]=pd.DataFrame(frame)
        return store[name]
    q={'rehab_audit':pd.DataFrame([dict(valid_row_groups=True,same_inputs_across_folds=True,
                                   recordings=2432,row_groups=10)]),
       'test_comparison':pd.DataFrame([dict(dataset=cs.D,mrs=100)])}
    def reps(field):
        return pd.DataFrame(np.full((5,9),.5),columns=['e'+str(i) for i in range(9)])
    with patch.multiple(cs,rd=q.get,checked=lambda _:pd.DataFrame(rows),arrays=data.get,
                        reports=reps,save=put),redirect_stdout(io.StringIO()):
        cs.rehab()
    report=store['18/rehab_summary'].set_index('method')
    assert abs(report.loc['patch','pooled']-100*(1-5/2432))<1.e-8
    a=store['18/rehab_groups'].set_index('other_method')
    assert a.loc['patch','personal_diff']==50 and a.loc['fixed','personal_diff']==0
    assert a.loc['patch','lo']<=50<=a.loc['patch','hi']


if __name__=='__main__':
    compare()
    groups()
    print('Synthetic 60 fits, 5 folds, case and person weightings OK')
