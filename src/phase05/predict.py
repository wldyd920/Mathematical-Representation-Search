"""Predict changes with dataset-group cross-fitting and no held-out scores as features."""
from bench import OPS,FAMILY,np,pd,torch,save,read
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import rankdata
from itertools import combinations

NAMES=list(OPS)
ANCHOR={"sgelu":"gelu","ssilu":"silu","smish":"mish"}
BEFORE={k:ANCHOR.get(k,"relu") for k in NAMES}
COLS="n width classes minority majority entropy signal abs_mean kurtosis zeros rough".split()
# Ordered operation counts and a Chebyshev fingerprint of the scalar expression.
COST=[1,3,2,3,2,1,4,3,4,3,2,1]


def signature(name):
    z=np.cos(np.pi*(np.arange(65)+.5)/65)
    x=torch.tensor(4*z,dtype=torch.float64,requires_grad=True)
    y=OPS[name](x)
    slope=torch.autograd.grad(y.sum(),x)[0].numpy()
    values=y.detach().numpy()
    coeff=np.polynomial.chebyshev.chebfit(z,values,8)
    return np.r_[COST[NAMES.index(name)],float(name in ANCHOR),coeff,
                 slope.min(),slope.max(),slope.mean(),np.std(slope),np.mean(values**2)]


SIG={n:signature(n) for n in NAMES}


def vec(a,b,with_math):
    ids=np.eye(len(NAMES))
    out=np.r_[ids[NAMES.index(a)],ids[NAMES.index(b)]]
    if with_math:
        out=np.r_[out,SIG[b]-SIG[a],SIG[b]]
    return out


def estimator(seed=4242):
    return ExtraTreesRegressor(n_estimators=64,max_features=.65,min_samples_leaf=2,
                               random_state=seed,n_jobs=1)


def ratio_rank(u,v):
    if np.ptp(u)<1e-9 or np.ptp(v)<1e-9:
        return 0.
    return np.corrcoef(rankdata(u),rankdata(v))[0,1]


def folds(desc):
    groups=sorted(set(desc.group))
    rng=np.random.default_rng(4905)
    blocks=np.array_split(rng.permutation(groups),5)
    for i,g in enumerate(blocks):
        mask=desc.group.isin(g)
        yield i,list(desc.index[~mask]),list(desc.index[mask])


def features(desc,d):
    r=desc.loc[d]
    return np.r_[r[COLS].to_numpy(float),float(r.kind=="table"),float(r.kind=="sequence"),float(r.kind=="image")]


def papers():
    p=read("04","pairs")
    p=p[(p.grade=="direct") & (p.task=="image") & (p.site=="activation")].copy()
    assert len(p)==27 and all(BEFORE[r.after]==r.before for r in p.itertuples())
    return p


def matrix(desc,ds,math,ops,steps):
    return np.stack([np.r_[features(desc,d),step,vec(BEFORE[k],k,math)]
                     for d in ds for step in steps for k in ops])


def model(desc,scores,tr,math=True,fraction=1,shuffle=False,exclude="",skip_paper=""):
    ops=[k for k in NAMES[1:] if FAMILY[k]!=exclude and FAMILY[BEFORE[k]]!=exclude]
    X=matrix(desc,tr,math,ops,[8,32])
    y=np.array([scores.loc[(d,step),k]-scores.loc[(d,step),BEFORE[k]]
                for d in tr for step in (8,32) for k in ops])
    weights=np.ones(len(y))
    # Each article has at most one local task's total weight. Missing profiles use
    # training medians and the image flag. Epochs do not convert to MLP steps.
    median=desc.loc[tr,COLS].median().values
    if fraction:
        for name,p in papers().groupby("paper"):
            if name==skip_paper:
                continue
            p=p[p.after.isin(ops)].sample(frac=1,random_state=317)
            if p.empty:
                continue
            n=round(fraction*len(p))
            p=p.iloc[:n]
            if not len(p):
                continue
            effects=p.benefit.to_numpy(float)
            if shuffle:
                effects=np.random.default_rng(309).permutation(effects)
            X=np.vstack([X,*[np.r_[median,0,0,1,20,vec(a,b,math)] for a,b in zip(p.before,p.after)]])
            y=np.r_[y,effects]
            weights=np.r_[weights,np.full(len(p),2*len(ops)*fraction/len(p))]
    return estimator().fit(X,y,sample_weight=weights)


def predict(m,desc,te,math):
    z=m.predict(matrix(desc,te,math,NAMES[1:],[8,32])).reshape(len(te),2,-1)
    z=np.concatenate((np.zeros((*z.shape[:2],1)),z),axis=2)
    for k,b in ANCHOR.items():
        z[:,:,NAMES.index(k)]+=z[:,:,NAMES.index(b)]
    return z


def time_prediction(desc,train,test,times):
    make=lambda tasks:matrix(desc,tasks,True,NAMES,[8,32])
    target=np.log([times.loc[(d,s),k] for d in train for s in (8,32) for k in NAMES])
    estimates=estimator().fit(make(train),target).predict(make(test))
    return np.exp(estimates).reshape(len(test),2,-1)


def aggregate(desc,rows,keys,cols):
    z=pd.DataFrame(rows)
    z["group"]=z.dataset.map(desc.group)
    return z.groupby(keys+["group"],as_index=False)[cols].mean()


def bootstrap(diff):
    a=np.asarray(diff)
    means=np.random.default_rng(529).choice(a,(10000,len(a)),replace=True).mean(1)
    return np.mean(a),*np.quantile(means,[.025,.975])


def benchmark():
    desc=read("05","data").set_index("dataset")
    trials=read("05","trials")
    def tab(col):
        return trials.pivot_table(index=["dataset","steps"],columns="activation",values=col)[NAMES]
    scores,times=tab("accuracy"),tab("ms")
    res,stats,families=[],[],[]
    methods={"A":(False,0,False),"B":(False,1,False),"C":(True,0,False),
             "D":(True,1,False),"D25":(True,.25,False),"D50":(True,.5,False),
             "shuffled":(True,1,True)}
    for fold,tr,te in folds(desc):
        assert not set(desc.loc[tr].group)&set(desc.loc[te].group)
        t_hat=time_prediction(desc,tr,te,times)
        pred={}
        for method,(math,frac,shuffle) in methods.items():
            m=model(desc,scores,tr,math,frac,shuffle)
            pred[method]=predict(m,desc,te,math)
        for fam in ("saturated","other"):
            m=model(desc,scores,tr,exclude=fam)
            pred["new_"+fam]=predict(m,desc,te,True)
        for i,d in enumerate(te):
            for j,step in enumerate([8,32]):
                y=scores.loc[(d,step)].values
                gain=y-y[0]
                groupmean=scores.loc[[(n,step) for n in tr]].copy()
                groupmean["group"]=[desc.loc[n,"group"] for n in tr]
                g=groupmean.groupby("group").mean().values
                pop=np.mean(g-g[:,0,None],axis=0)
                rank=np.mean([rankdata(u) for u in g],axis=0)
                info=dict(fold=fold,dataset=d,steps=step)
                for a,k in enumerate(NAMES):
                    res.append(dict(**info,activation=k,accuracy=y[a],gain=gain[a],ms=times.loc[(d,step),k],
                                    predicted_ms=t_hat[i,j,a],prior=pop[a],avg_rank=rank[a],
                                    **{name:z[i,j,a] for name,z in pred.items()}))
                for key in ("saturated","other"):
                    mask=np.array([FAMILY[k]==key for k in NAMES])
                    u=pred["new_"+key][i,j,mask]
                    actual=gain[mask]
                    families.append(dict(**info,family=key,mae=np.mean(abs(u-actual)),
                                         zero=np.mean(abs(actual)),rho=ratio_rank(u,actual),
                                         regret=max(actual)-actual[u.argmax()]))
                for name,z in dict(**{k:pred[k][i,j] for k in methods},prior=pop,avg_rank=rank,
                                   relu=np.zeros(12),random=np.zeros(12)).items():
                    ix=np.argsort(-z,kind="stable")
                    best=max(y)
                    one=best-y[ix[0]]
                    two=best-max(y[ix[:2]])
                    if name=="random":
                        one=best-y.mean()
                        two=best-np.mean([max(a,b) for a,b in combinations(y,2)])
                    if name=="relu":
                        two=one
                    err=np.mean(abs(z[1:]-gain[1:])) if name not in ("random","avg_rank") else np.nan
                    stats.append(dict(**info,method=name,top1=one,top2=two,mae=err,
                        rho=ratio_rank(z,y),choice=NAMES[ix[0]] if name!="random" else ""))
        print("cross-fit",fold,flush=True)
    save("05","predictions",res)
    save("05","regret",stats)
    save("05","unseen",families)
    macro=aggregate(desc,stats,["steps","method"],["top1","top2","mae","rho"])
    save("05","macro",macro.groupby(["steps","method"],as_index=False)[["top1","top2","mae","rho"]].mean())
    diffs=[]
    for step,z in macro.groupby("steps"):
        wide=z.pivot(index="group",columns="method",values="top2")
        for a,b in [("D","avg_rank"),("D","random"),("D","prior"),("C","A"),("D","B"),
                    ("D","C"),("D","shuffled"),("B","A")]:
            diff=wide[b]-wide[a]
            mean,lo,hi=bootstrap(diff)
            diffs.append(dict(steps=step,method=a,reference=b,reduction=mean,low=lo,high=hi,
                              win=sum(diff>1e-7),loss=sum(diff< -1e-7)))
    save("05","paired",diffs)
    rows=[]
    for article,p in papers().groupby("paper"):
        m=model(desc,scores,list(desc.index),skip_paper=article)
        x=np.stack([np.r_[desc[COLS].median().values,0,0,1,20,vec(a,b,True)] for a,b in zip(p.before,p.after)])
        for r,y in zip(p.itertuples(),m.predict(x)):
            rows.append(dict(article=article,id=r.id,observed=r.benefit,estimate=y,mae=abs(y-r.benefit)))
    save("05","paper_transfer",rows)


if __name__=="__main__":
    benchmark()
