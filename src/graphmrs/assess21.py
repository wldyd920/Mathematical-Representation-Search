"""Score only once all out-of-group predictions are present."""
from shared import np,pd,WORK,save,OUT,table,seedof
from fit21 import BASE,TASKS,ARCH,SEEDS,TREES,tau,assign
from cells20 import OPS
from itertools import combinations
from scipy.stats import kendalltau


def metric(y,s,p,ix):
    a,b=y[ix],s[ix]
    j=np.argmax(b,axis=0)
    return (tau(a,b),abs(p[ix]-a).mean(axis=0),
            a.max(axis=0)-a[j,np.arange(3)])


def matched_pairs(codes,fold,groups):
    """One fixed shuffled disjoint pairing per fold among equal-token multisets."""
    pairs=[]
    rng=np.random.default_rng(2117)
    for _,ii in pd.Series(codes).groupby(pd.Series([''.join(sorted(c))+str(k)
                                                    for c,k in zip(codes,fold)])).groups.items():
        arr=rng.permutation(list(ii))
        pairs.extend((i,j) for i,j in zip(arr[::2],arr[1::2]) if groups[i]!=groups[j])
    return np.array(pairs,dtype=int).T


def one(model,fold,seed):
    scores,preds,idx=[],[],[]
    for k in range(5):
        with np.load(BASE/f'{model}_{k}_{seed}.npz') as r:
            assert (fold[r["idx"]]==k).all()
            scores.append(r['score']);preds.append(r['pred']);idx.extend(r['idx'])
    assert sorted(idx)==list(range(len(fold)))
    i=np.argsort(idx)
    return np.vstack(scores)[i],np.vstack(preds)[i]


def compare(g,y,scores,fold,reps=1000):
    """Within each fold resample whole path signatures and keep all tasks paired."""
    cmp=[('dag','set'),('dag','adj'),('poincare','dag'),('product','dag'),
         ('dag','slot_cat'),('dag','path_et')]
    methods=sorted({name for pair in cmp for name in pair})
    rng=np.random.default_rng(2119)
    m=np.zeros((reps+1,len(methods)))
    for k in range(5):
        ix=np.flatnonzero(fold==k)
        gg=list(pd.Series(g[ix],index=ix).groupby(g[ix]).groups.values())
        ind=[np.array(z,dtype=int) for z in gg]
        for b in range(reps+1):
            j=ix if b==0 else np.concatenate([ind[u] for u in rng.integers(len(ind),size=len(ind))])
            for i,name in enumerate(methods):
                m[b,i]+=tau(y[j],scores[name][j]).mean()/5
        print('bootstrap fold',k,flush=True)
    res=[]
    for a,b in cmp:
        alpha=.025 if a in ('product','poincare') else .05
        d=m[:,methods.index(a)]-m[:,methods.index(b)]
        lo,hi=np.quantile(d[1:],[alpha/2,1-alpha/2])
        res.append(dict(left=a,right=b,difference=d[0],lo=lo,hi=hi,
                        coverage=1-alpha,draws=reps))
    return save('21/contrasts',res)


def main():
    data=pd.read_csv(WORK/"cells_measured.csv",keep_default_na=False)
    g=data.path_group.to_numpy()
    fold=assign(g)
    y=data[TASKS].to_numpy()
    group=pd.Series(g)
    rng=np.random.default_rng(2107)
    reps=np.zeros(len(y),dtype=bool)
    for key,ix in group.groupby(group).groups.items():
        reps[rng.choice(ix)]=True
    l,r=matched_pairs(data.code.to_numpy(),fold,g)
    conds=dict(all=np.ones(len(g),bool),one_per_path=reps,connected=g!='dead')
    raw,matched,seed_rows,outs=[],[],[],{}
    base=pd.DataFrame(dict(cell_id=data.cell_id,fold=fold,representative=reps.astype(int)))
    for name in list(ARCH)+TREES:
        a=[]
        for seed in SEEDS:
            s,p=one(name,fold,seed)
            a.append((s.astype(float),p))
            for k in range(5):
                t,e,d=metric(y,s,p,np.where(fold==k)[0])
                seed_rows.append(dict(model=name,seed=seed,fold=k,tau=t.mean(),mae=e.mean(),regret=d.mean()))
        s,p=np.mean(a,axis=0)
        outs[name]=s
        for j,task in enumerate(TASKS):
            base[name+'_'+task]=s[:,j]
            base[name+'_cal_'+task]=p[:,j]
            valid=y[l,j]!=y[r,j]
            margins=(y[l,j]-y[r,j])*(s[l,j]-s[r,j])
            matched.append(dict(model=name,task=task,pairs=valid.sum(),correct=(margins>0).sum(),
                                half_ties=((margins==0)&valid).sum(),
                                rate=((margins[valid]>0)+.5*(margins[valid]==0)).mean()))
        for view,mask in conds.items():
            for k in range(5):
                ix=np.flatnonzero((fold==k)&mask)
                t,e,d=metric(y,s,p,ix)
                for j,task in enumerate(TASKS):
                    raw.append(dict(model=name,fold=k,task=task,view=view,n=len(ix),
                                    tau=t[j],mae=e[j],regret=d[j]))
    save('21/seeds',seed_rows)
    df=save('21/by_fold',raw)
    st=save('21/matched',matched)
    report=df.groupby(['model','view'])[['tau','mae','regret']].mean().reset_index()
    report['matched_accuracy']=report.model.map(st.groupby('model').rate.mean()).where(report.view=='all')
    save('21/summary',report)
    # No original performance table embedded. Re-evaluate against the pinned upstream data.
    base.to_csv(OUT/'21/predictions.csv.gz',index=False,float_format='%.17g',lineterminator='\n',
                compression=dict(method='gzip',compresslevel=5,mtime=0))
    print(report[report.view=='all'].to_string(index=False),flush=True)
    print(compare(g,y,outs,fold).to_string(index=False))


if __name__=='__main__':
    main()
