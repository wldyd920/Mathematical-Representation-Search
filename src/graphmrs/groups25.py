"""Training-only sensitivity after finding whole-window deduplication inadequate.

Use documented source IDs or exact overlapping-window components. Never select
or charge new candidates against original outer TEST. See 25-groups-plan.md.
"""
from collections import defaultdict
import sys
import json
import hashlib
import gc
from sklearn.model_selection import StratifiedGroupKFold
from shared import OUT,WORK,save,table,get_file,np,pd,digest
from panel25 import train,hashes,splits,DATASET_SEED
from monster25 import obtain,REVISIONS,INDEX
from refit25 import decode
from outer25 import combine
from execute import Program,TrialBank,warm
from verify25 import all_locked
from threadpoolctl import threadpool_limits
from crowd25 import RAW,DATA,values
import torch

PRE='25/groups/'
BID='BIDMC32HR_disc'
PANEL=[BID,DATA,'FordChallenge','STEW','USCActivity']


class Components:
    def __init__(self,n):
        self.parent=np.arange(n)
    def root(self,i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]]
            i=self.parent[i]
        return i
    def join(self,i,j):
        a,b=self.root(i),self.root(j)
        self.parent[max(a,b)]=min(a,b)
    def same(self,keys):
        first={}
        for i,k in enumerate(keys):
            self.join(i,first.setdefault(k,i))
    def ids(self):
        return np.asarray([self.root(i) for i in range(len(self.parent))])


def connected(x):
    # Each ordered pair (prefix, suffix) is examined in one pass.
    c=Components(len(x))
    assert x.shape[1:]==(2,4000) and np.isfinite(x).all()
    x[x==0]=0
    prefix=defaultdict(list)
    for i,z in enumerate(x):
        prefix[z[:,:96].tobytes()].append(i)
    for off in range(125,3001,125):
        for j,a in enumerate(x[:,:,off:]):
            hits=prefix.get(a[:,:96].tobytes(),[])
            if hits and (np.ptp(a,axis=1)>0).all():
                for i in hits:
                    if i!=j and np.array_equal(a,x[i,:,:-off]):
                        c.join(i,j)
    return c.ids()


def original_groups(d):
    if d==BID:
        x,_=decode(d,'TRAIN')
        return connected(x),None,None
    rev=REVISIONS[d]
    key=d+'_subject_id.csv'
    idx=obtain(d,INDEX)
    meta=json.loads((WORK/'refs25'/(d+'-'+rev+'.json')).read_text(encoding='utf8'))
    info=next(x for x in meta if x['path']==key)
    url=f'https://huggingface.co/datasets/monster-monash/{d}/resolve/{rev}/{key}'
    f=get_file('refs25/mon/'+d+'/'+key,url,size=info['size'])
    if 'lfs' in info:
        from shared import shafile
        assert shafile(f)==info['lfs']['oid']
    else:
        assert hashlib.sha1(b'blob '+str(info['size']).encode()+b'\0'+f.read_bytes()).hexdigest()==info['oid']
    ids=np.loadtxt(f,dtype=int)
    test=np.loadtxt(idx,dtype=int)
    tr=np.setdiff1d(np.arange(len(ids)),test)
    g=table('25/monster_split')
    g=g[g.dataset==d]
    assert len(g)==2 and g.label_mismatch.eq(0).all() and g.float32_exact.eq(g.n).all()
    return ids[tr],len(set(ids[test])),len(set(ids[tr])&set(ids[test]))


def sample(pool,y,max_n,seed):
    rng=np.random.default_rng(seed)
    blocks=[rng.permutation(pool[y[pool]==k]) for k in np.unique(y[pool])]
    head=np.array([b[0] for b in blocks])
    rest=np.concatenate([b[1:] for b in blocks])
    return rng.permutation(np.r_[head,rng.permutation(rest)[:max_n-len(head)]])


def check(x,y,g,who,fits):
    keys=hashes(x)
    tree=Components(len(x))
    tree.same(keys)
    tree.same(g)
    group=tree.ids()
    assert len(set(group))>=3
    ix=np.sort(np.unique(keys,return_index=True)[1])
    assert len(set(keys))==len(ix)
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=DATASET_SEED)
    votes=fits[fits.method.str.endswith('_vote')].copy()
    programs=[Program.read(code) for code in sorted(votes.program.unique())]
    measured=[]
    assignments=[]
    held=set()
    for r,(tr,va) in enumerate(splitter.split(ix,y[ix],group[ix])):
        seed=DATASET_SEED+r
        a,b=splits(y,keys,seed)
        m=len(set(group[a])&set(group[b]))
        shared=np.isin(group[b],group[a]).sum()
        p=sample(ix[tr],y,512,seed)
        q=sample(ix[va],y,256,seed+3000)
        assert set(group[p]).isdisjoint(group[q]) and set(keys[p]).isdisjoint(keys[q])
        assert set(group[ix[va]]).isdisjoint(held)
        held.update(group[ix[va]])
        assignments.append(dict(panel=who,repeat=r,groups=len(set(g)),components=len(set(group)),
            old_shared=m,old_covered=shared,old_validation=len(b),new_shared=0,ntrain=len(p),nval=len(q),
            missing_train=len(set(y)-set(y[p])),missing_val=len(set(y)-set(y[q])),
            unseen=int((~np.isin(y[q],y[p])).sum()),fit_hash=digest(p.astype('<i8').tobytes()),
            validation_hash=digest(q.astype('<i8').tobytes())))
        bank=TrialBank(x[p],y[p],x[q])
        for prog in programs:
            pred,_=bank.fit_one(prog)
            measured.append(dict(panel=who,repeat=r,program=prog.code,n=len(q),hits=int((y[q]==pred).sum())))
    assert held==set(group[ix])
    obs=pd.DataFrame(measured)
    results=obs.assign(score=obs.hits/obs.n).groupby('program').score.mean()
    refs=[]
    new=[]
    for method,rows in votes.groupby('method',sort=False):
        arm=method.removesuffix('_vote')
        order=rows.program.tolist()
        v=results.loc[order].to_numpy()
        old=rows.inner.to_numpy(dtype=float)
        assert np.allclose(rows.weight,old**4/(old**4).sum())
        assert order[old.argmax()]==fits[fits.method==arm+'_search'].program.item()
        best=order[v.argmax()]
        new.append(dict(method=arm+'_search',program=best,weight=1.))
        w=v**4/(v**4).sum() if v.sum() else np.ones(len(v))/len(v)
        for program,weight in zip(order,w):
            new.append(dict(method=method,program=program,weight=weight))
        refs.append(dict(panel=who,arm=arm,first=order[0],first_old=100*old[0],first_group=100*v[0],
                    old_pick=order[old.argmax()],group_pick=best,changed=int(v.argmax()!=old.argmax()),
                    old_winner=100*old.max(),old_winner_group=100*v[old.argmax()],group_winner=100*v.max()))
    return pd.DataFrame(assignments),obs,pd.DataFrame(refs),pd.DataFrame(new)


def panel():
    assignments,measured,choices,sources=[],[],[],[]
    for d in PANEL:
        x,y,_,_=train(d)
        ids,n_test,overlap=original_groups(d)
        assert len(ids)==len(y)
        sources.append(dict(dataset=d,train_n=len(ids),train_groups=len(set(ids)),
                            test_groups=n_test,shared_groups=overlap))
        df=table(f'25/{d}/inner')
        mean=df.assign(value=df.hits/df.n).groupby('program').value.mean()
        fits=table(f'25/{d}/selection')
        fits['inner']=fits.program.map(mean)
        a,b,c,_=check(x,y,ids,d,fits)
        assignments.append(a)
        measured.append(b)
        choices.append(c)
        print('group check',d,len(set(ids)),c.changed.sum(),flush=True)
        del x
        gc.collect()
    for name,frames in [('splits',assignments),('inner',measured),('impact',choices)]:
        save(PRE+name,pd.concat(frames,ignore_index=True))
    save(PRE+'ids',sources)


def people():
    # Read predictions confined to the original training participants.
    x,y,_,_=train(DATA)
    g,_,_=original_groups(DATA)
    original=table('25/crowd/scores')
    full=table('25/crowd/choices')
    resources=table('25/crowd/resources')
    changes,assignments,scores,inner,weights=[],[],[],[],[]
    for k,person in enumerate(np.unique(g)):
        v=person==g
        f=full[full.fold==k]
        a,b,c,w=check(x[~v],y[~v],g[~v],k,f)
        assignments.append(a)
        changes.append(c)
        inner.append(b)
        weights.append(w.assign(fold=k))
        pred={}
        for code in w.program.unique():
            with np.load(RAW/str(k)/(code+'.npz'),allow_pickle=False) as data:
                z=data['hat']
                r=resources[(resources.fold==k)&(resources.program==code)]
                assert len(z)==v.sum() and r.prediction_sha.item()==digest(z.astype('<i8').tobytes())
                pred[code]=z
        old=combine(f[f.method.isin(w.method)],pred,2)
        for name,h in combine(w,pred,2).items():
            line=original[(original.fold==k)&(original.method==name)]
            prev=old[name]
            assert digest(prev.astype('<i8').tobytes())==line.prediction_sha.item()
            assert int((y[v]==prev).sum())==line.hits.item()
            scores.append(dict(fold=k,method=name,**values(y[v],h),original=line.accuracy.item(),
                original_balanced=line.balanced.item(),different=(h!=prev).sum()))
        print('checked nested subject',k,flush=True)
    for name,frames in [('people_splits',assignments),('people_inner',inner),
                 ('people_impact',changes),('people_weights',weights)]:
        save(PRE+name,pd.concat(frames,ignore_index=True))
    df=save(PRE+'people_scores',scores)
    summary=df.groupby('method')[['accuracy','original','balanced','original_balanced']].mean().reset_index()
    print(save(PRE+'people_summary',summary).round(4).to_string(index=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        all_locked()
        warm()
        {'panel':panel,'people':people}[sys.argv[1]]()
