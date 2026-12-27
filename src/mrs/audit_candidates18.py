"""Independent checks of the post-screen follow-up, using the public predictions.

Do not import model or candidate scorer. No individual group identifier is output.
"""
import hashlib
import sys
import numpy as np
import pandas as pd
from check18 import csv,near,OUT,RESULT,DATA,read
from sklearn.metrics import accuracy_score,balanced_accuracy_score


def verify(key):
    for r in csv(key+'_sha256').itertuples():
        assert hashlib.sha256((OUT/r.file).read_bytes()).hexdigest()==r.sha256
    return csv(key+'_predictions')


def digest(a):
    h=hashlib.sha256(str((a.shape,a.dtype.str)).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def decode(row,key,size,C):
    a=np.array([int(value) for value in row[key].split()],dtype=np.int32)
    assert len(a)==size and 0<=a.min()<=a.max()<C
    assert digest(a)==row[key+'_hash']
    return a


def boot(blocks,rep=20000):
    rng=np.random.default_rng(18054)
    n=sum(len(a) for a in blocks)
    boot=np.zeros(rep)
    full=np.concatenate(blocks)
    for a in blocks:
        ix=rng.integers(len(a),size=(rep,len(a)))
        boot+=np.sum(a[ix],1)/n
    omission=[np.delete(full,i).mean() for i in range(n)]
    return [full.mean(),*np.percentile(boot,[2.5,97.5]),min(omission),max(omission),
            (full>1.e-7).sum(),(abs(full)<=1.e-7).sum(),(full< -1.e-7).sum()]


def rehab():
    keys=verify('rehab')
    assert keys.reuse.dtype==bool and keys.reuse.sum()==1
    p=keys.set_index(['fold','arm'])
    assert p.at[(0,'mrs'),'reuse']
    y0=csv('predictions').query('dataset=="UCDHE-Rowing-MC"').sort_values('case')
    scores=csv('rehab_scores').set_index('fold')
    released=csv('rehab_comparisons').set_index(['fold','name'])
    means=csv('rehab_summary').set_index('method')
    grp=csv('rehab_groups').set_index('other_method')
    src=DATA/'rehab-18'
    for row in csv('rehab_files').itertuples():
        assert hashlib.sha256((src/row.key).read_bytes()).hexdigest()==row.sha256
    comps={}
    for k in ['accuracy','balanced_accuracy']:
        table=pd.read_csv(src/(k+'_ensemble.csv')).query('dataset=="UCDHE_clf_mc_Rowing"')
        comps[k]=table.drop(columns='dataset').set_index('fold')
    ids=set()
    methods=['mrs','fixed','patch']
    nobs=[]
    blocks={'patch':[],'fixed':[]}
    for i in range(5):
        def load(field,part):
            return np.load(src/f'fold{i}'/f'{field}_{part}_fold{i}.npy',allow_pickle=False).ravel()
        classes=sorted(set(str(x).lower() for x in load('y','train')))
        t=np.array([classes.index(str(x).lower()) for x in load('y','test')])
        s=load('s','test')
        assert not (set(s)&set(load('s','train')) or set(s)&ids)
        ids.update(s)
        nobs.append(len(t))
        pred={}
        for name in methods:
            arm='patch' if name=='patch' else 'mrs'
            field='fixed' if name=='fixed' else 'pred'
            b=decode(p.loc[(i,arm)],field,len(t),5)
            pred[name]=b
            acc=100*accuracy_score(t,b)
            bal=100*balanced_accuracy_score(t,b)
            near([acc,bal,(t==b).sum()],scores.loc[i,[name,name+'_balanced',name+'_correct']].to_numpy(float))
            near([acc,bal],released.loc[(i,name),['accuracy','balanced']].to_numpy(float))
            if i==0 and arm=='mrs':
                assert np.array_equal(b,y0.mrs.values)
        for z in blocks:
            dif=(pred['mrs']==t).astype(int)-(pred[z]==t).astype(int)
            vals=np.array([100*dif[s==who].mean() for who in sorted(set(s))])
            blocks[z].append(vals)
            if z=='patch':
                near([(dif>0).sum(),(dif<0).sum()],scores.loc[i,['mrs_only','patch_only']].to_numpy(float))
        for m in comps['accuracy']:
            near([100*frame.at[i,m] for frame in comps.values()],
                 released.loc[(i,m),['accuracy','balanced']].to_numpy(float))
    assert sum(nobs)==2432 and len(ids)==52 and len(means)==12
    for name,r in means.iterrows():
        a=released.xs(name,level='name').sort_index()
        vals=a.accuracy.to_numpy()
        near([vals[0],np.mean(vals),np.mean(vals[1:]),np.dot(vals,nobs)/sum(nobs),a.balanced.mean()],
             [r.original,r['mean'],r.nonzero_folds,r.pooled,r.balanced])
        diff=scores.mrs.values-vals
        near([diff.mean(),diff[1:].mean(),(diff>1.e-7).sum(),(abs(diff)<=1.e-7).sum()],
             [r.mrs_minus_other,r.mrs_minus_other_1to4,r.mrs_wins,r.draws])
    for name,values in blocks.items():
        cols='personal_diff lo hi omit_min omit_max wins ties losses'.split()
        near(boot(values),grp.loc[name,cols].to_numpy(float))
    print('Verified 5 source folds, 2432 test rows, 52 row groups, 12 methods and group intervals')


def stability():
    preds=verify('stability')
    assert len(preds)==60 and not preds.duplicated(['dataset','seed']).any()
    files=pd.read_csv(RESULT/'sealed_files.csv').set_index('file').sha256.to_dict()
    scores=csv('stability_scores').set_index(['dataset','seed'])
    results=csv('stability_summary').set_index('dataset')
    control=csv('leader_check').set_index('dataset')
    raw=csv('predictions')
    for d in results.index:
        r=results.loc[d]
        a=read(d+'_TRAIN.ts',files)
        b=read(d+'_TEST.ts',files)
        classes=sorted(set(a))
        y=np.array([classes.index(t) for t in a])
        t=np.array([classes.index(t) for t in b])
        baseline=raw[raw.dataset==d].sort_values('case').mrs.values
        assert (baseline==t).sum()==r.original_hits
        chunk=preds[preds.dataset==d].set_index('seed')
        assert sorted(chunk.index)==list(range(18001,18021))
        mrs,fixed=[],[]
        for seed,row in chunk.iterrows():
            rng=np.random.default_rng(seed)
            discard=[]
            for label in range(len(classes)):
                ix=np.where(y==label)[0]
                rng.shuffle(ix)
                discard+=ix[:ix.size//10].tolist()
            used=np.delete(np.arange(len(y),dtype=np.int64),discard)
            assert digest(used)==row.index_hash and len(used)==row.train
            p=decode(row,'pred',len(t),len(classes))
            f=decode(row,'fixed',len(t),len(classes))
            mrs.append(100*accuracy_score(t,p))
            fixed.append(100*accuracy_score(t,f))
            s=scores.loc[(d,seed)]
            near([mrs[-1],fixed[-1],sum(p==t),sum(f==t),sum(p!=baseline)],
                 [s.mrs,s.fixed,s.hits,s.fixed_hits,s.changed_labels])
        dif=np.array(mrs)-np.array(fixed)
        v=np.array(mrs)-control.at[d,'expanded']
        near([np.mean(mrs),np.min(mrs),np.max(mrs),np.median(mrs),np.mean(fixed),np.mean(dif),
              (v>1.e-7).sum(),(abs(v)<=1.e-7).sum(),(v< -1.e-7).sum()],
             [r['mean'],r.minimum,r.maximum,r['median'],r.fixed,r.difference,r.above,r.tie,r.below])
    print('Verified all 60 training subsets and both predictions for each test case')


def test():
    a=np.array([0,2,1],dtype=np.int32)
    assert np.array_equal(decode({'p':'0 2 1','p_hash':digest(a)},'p',3,3),a)
    near(boot([np.array([1.,1.]),np.array([-1.,-1.])]),[0,0,0,-1/3,1/3,2,0,2])
    print('Supplementary check tests passed')


if __name__=='__main__':
    {'test':test,'stability':stability,'rehab':rehab}[sys.argv[1]]()
