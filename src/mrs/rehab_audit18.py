"""Resolve whether the supplied motion recordings can be paired across folds."""
from collections import Counter,defaultdict
import json
import numpy as np
import pandas as pd
from rehab_files18 import load,audit,DIR,D
from tasks import save,digest
from measure18 import read
from score18 import labels_for
from lock18 import verify

KEY='UCDHE_clf_mc_Rowing'


def sample(f,part):
    x=load(f,part,'x')
    y=np.char.lower(load(f,part,'y').astype(str).ravel())
    s=load(f,part,'s').ravel()
    roster=load(f,part,'subjects').ravel()
    assert x.ndim>=3 and x.shape[0]==len(y)==len(s)
    assert x.shape[1:] in ((16,161),(8,2,161))
    assert np.isfinite(x).all() and len(roster)==len(np.unique(roster))
    return x.reshape(-1,16,161),y,s,roster


def arrays(f):
    x,y,s,_=sample(f,'train')
    v,t,w,_=sample(f,'test')
    cls=np.unique(y)
    assert len(cls)==5 and set(t)==set(cls)
    return x,np.searchsorted(cls,y).astype(np.int64),v,np.searchsorted(cls,t).astype(np.int64),s,w


def reports(which):
    q=pd.read_csv(DIR/(which+'_ensemble.csv'))
    a=q[q.dataset==KEY].set_index('fold').sort_index().drop(columns='dataset')
    assert a.shape==(5,9) and a.index.tolist()==list(range(5))
    assert np.isfinite(a.to_numpy()).all() and a.min().min()>=0 and a.max().max()<=1
    return a


def check():
    verify()
    audit()
    meta=json.loads((DIR/'info.json').read_text())
    assert meta['n_dim']==2 and meta['n_joints']==8 and meta['length_TS']==161 and meta['nb_classes']==5
    x,y,v,classes,_,_=read(D)
    outcome,c=labels_for(D)
    assert np.array_equal(classes,c)
    assert np.array_equal(classes,np.unique(np.char.lower(load(0,'train','y'))))
    public=reports('accuracy')
    folds=[];parts=[]
    pooled=[];all_test=[]
    direct=[];metadata=[]
    linked=defaultdict(set)
    for f in range(5):
        u,b,q,t,s,w=arrays(f)
        names={'train':(u,b,s),'test':(q,t,w)}
        exact=[];recording=[]
        assert len(u)+len(q)==len(x)+len(v)==2432
        assert (np.abs(public.loc[f].values*len(q)-np.rint(public.loc[f].values*len(q)))<1.e-8).all()
        for part,(X,Y,S) in names.items():
            declared=load(f,part,'subjects')
            tr=part=='train'
            ids=np.unique(S)
            before=x if tr else v
            prev_y=y if tr else outcome
            hashes=[digest(a) for a in X]
            keys=[(h,int(k)) for h,k in zip(hashes,Y)]
            for h,k in zip(hashes,S):
                linked[h].add(int(k))
            recording.extend(keys)
            if not tr:
                all_test+=keys
            row=dict(fold=f,part=part,n=len(X),roster_n=len(declared),observed_n=len(ids),
                 row_codes_outside_roster=len(set(ids)-set(declared)),
                 roster_codes_without_rows=len(set(declared)-set(ids)),
                 channels=X.shape[1],length=X.shape[2],classes=len(np.unique(Y)),
                 input_hash=digest(X),encoded_hash=digest(Y),distinct_inputs=len(set(hashes)))
            if f==0:
                ix=np.array_equal(X,before)
                lab=np.array_equal(Y,prev_y)
                exact.append(ix and lab)
                row.update(matches_multiverse=ix,labels_match=lab,
                           max_abs=float(abs(X-before).max()) if X.shape==before.shape else None)
            parts.append(row)
        pooled.append(Counter(recording))
        a,b=set(s),set(w)
        aw,bw=(set(load(f,part,'subjects')) for part in ('train','test'))
        direct.append((a,b));metadata.append((aw,bw))
        folds.append(dict(fold=f,ntrain=len(s),ntest=len(w),train_groups=len(a),test_groups=len(b),
                 row_intersection=len(a&b),roster_intersection=len(aw&bw),nrow_ids=len(a|b),
                 nroster_ids=len(aw|bw),matching_archive=bool(all(exact)) if f==0 else None,
                 same_recordings=pooled[-1]==pooled[0]))
    review=pd.DataFrame(folds)
    # Two distinct metadata sources. Never infer a subject identity from their numerical codes.
    def group_audit(g):
        universe=g[0][0]|g[0][1]
        same=all(a|b==universe and not a&b for a,b in g)
        once=Counter(k for a,b in g for k in b)==Counter(universe)
        return len(universe),same,once
    u,same,once=group_audit(direct)
    a,m_same,m_once=group_audit(metadata)
    inconsistent=sum(len(k)!=1 for k in linked.values())
    complete=Counter(all_test)==pooled[0] and review.same_recordings.all()
    valid=bool(complete and same and once and inconsistent==0)
    save(parts,'18/rehab_parts','%.14g')
    save(review,'18/rehab_folds')
    z=save([dict(recordings=sum(pooled[0].values()),distinct_inputs=len(linked),
            same_inputs_across_folds=complete,recordings_with_inconsistent_group=inconsistent,
            row_groups=u,same_participants=same,each_tested_once=once,roster_groups=a,
            same_roster=m_same,each_rostered_once=m_once,
            roster_equal=all(pair==r for pair,r in zip(direct,metadata)),valid_row_groups=valid)],
            '18/rehab_audit')
    print(review.to_string(index=False))
    print(z.to_string(index=False))
    print(pd.DataFrame(parts).head(2).drop(columns=['input_hash','encoded_hash']).to_string(index=False))
    if not complete:
        raise ValueError('Check recording alignment before any fitting.')
    if not valid:
        print('Subject inference disabled: record labels not validated.')


if __name__=='__main__':
    check()
