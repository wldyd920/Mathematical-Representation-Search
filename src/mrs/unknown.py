"""Stage 13. No descriptor is fitted with target held-out family scores."""
from tasks import np,pd,save,HERE,RES,CACHE,DEVELOPMENT,origin,NAMES
from effects import path,SEEDS,OPTIONS,PAIRS,EX,build,representative
from context import OPS,DATA
from pilots import PATH
from stats_mrs import cvfolds,contrast
from regress import weight_groups
from public_scores import references
from scipy.linalg import solve
from itertools import combinations

TOP=RES/'13'
CATEGORIES={'pointwise':['aligned','standard','direction'],
            'transform':['integral','frequency','wavelet'],
            'dependence':['lag','covariance','geometry'],
            'local':['blocks','motif','edge']}
HIDDEN={k:np.array([NAMES.index(z) for z in row]) for k,row in CATEGORIES.items()}


def predict(a,b,y,groups,lam=.15):
    """Small weighted ridge with fitted centering; axes are dataset, ..., feature."""
    assert a.shape[:-1]==y.shape
    u=a.reshape(-1,a.shape[-1])
    v=b.reshape(-1,b.shape[-1])
    counts=int(len(u)/len(groups))
    w=np.repeat(weight_groups(groups)/counts,counts)
    z=y.ravel()
    mean=w@u
    sd=np.sqrt(w@((u-mean)**2))
    keep=sd>1.e-7
    if not keep.any():
        return np.full(b.shape[:-1],w@z)
    x=(u[:,keep]-mean[keep])/sd[keep]
    test=np.clip((v[:,keep]-mean[keep])/sd[keep],-5,5)
    cov=x.T@(x*w[:,None])+lam*np.eye(x.shape[1])
    coef=solve(cov,x.T@(w*(z-w@z)),assume_a='pos',check_finite=False)
    value=test@coef+w@z
    return value.reshape(b.shape[:-1])


def artificial():
    """A fixed probe of each code path. No target task, labels, or prior scores."""
    rng=np.random.default_rng(1301)
    t=np.arange(96)/96.
    points=[]
    for i in (1,3,9,19):
        s=np.stack([np.sin(2*np.pi*i*t),np.cos(2*np.pi*i*t),np.sin(4*np.pi*i*t)])
        points += [s,np.roll(s,5,axis=1),s*2,s+1,s[:,::-1],s[[1,0,2]],
                   s+.35*rng.normal(size=s.shape),s*(t>.4),np.sign(s)]
    x=np.stack(points)
    descr=[]
    for name in NAMES:
        k=representative(build(name,x,x[:1])).k
        d=k.diagonal()
        D=np.maximum(0,d[:,None]+d[None]-2*k)
        pivot=np.arange(0,len(x),9)
        delta=D[pivot[:,None],pivot[:,None]+np.arange(1,9)].mean(0)
        between=D[np.ix_(pivot,pivot)][np.triu_indices(len(pivot),1)]
        descr.append(np.r_[delta,between])
    F=np.array(descr)
    tab=pd.DataFrame(F,columns=['shift','gain','offset','reverse','channels','noise','window','sign']+
                         [f'frequency_{i}_{j}' for i,j in combinations([1,3,9,19],2)])
    tab.insert(0,'op',NAMES)
    save(tab,'13/probes')
    return F


def numbers():
    data,acc,proxy,pilot,delta,cond=[],[],[],[],[],[]
    for d in DEVELOPMENT:
        for seed in SEEDS:
            with np.load(path(d,seed),allow_pickle=False) as z:
                u=z['correct']*100./int(z['validation'])
                info=z['info']
                data.append(info[0,:9]) # Global input summary only, before op-specific values.
                acc.append(u[:12])
                delta.append(u[EX]-u[12:78,None])
            with np.load(PATH/f'{d}-{seed}.npz',allow_pickle=False) as z:
                proxy.append(z['approx_single'])
                pilot.append(z['pilot_single'])
                press=z['pilot_triple'][EX-78]
            with np.load(DATA/f'{d}_{seed}.npz',allow_pickle=False) as z:
                # Local absolute, not position-relative, candidate covariates.
                cond.append(np.concatenate([z['behavior'][...,:5],z['residual'],z['cka'],press[...,None]],axis=-1))
    return tuple(np.asarray(a).reshape(len(DEVELOPMENT),2,*a[0].shape)
                 for a in (data,acc,proxy,pilot,delta,cond))


def evaluate(rows,section,tag,ds,kind,indices,truth,est,fold,maximum=True):
    assert truth.shape==est.shape and len(indices)==len(est)
    pred=np.clip(est,0,100) if maximum else np.clip(est,-100,100)
    if not np.isfinite(pred).all():
        raise ValueError(tag)
    best=truth.max(-1)
    mask=np.isclose(pred,pred.max(-1,keepdims=True),atol=1.e-9,rtol=0)
    chosen=(truth*mask).sum(-1)/mask.sum(-1)
    err=np.abs(pred-truth)
    for m,l in enumerate(indices):
        rows.append(dict(section=section,model=tag,dataset=ds[l],group=origin(ds[l]),family=kind,fold=fold,
            n=truth[m].size,mae=err[m].mean(),bias=(pred[m]-truth[m]).mean(),within1=(err[m]<=1.).mean(),
            avg=truth[m].mean(),ceiling=best[m].mean(),pick=chosen[m].mean(),
            regret=(best[m]-chosen[m]).mean(),exact=(abs(best[m]-chosen[m])<1.e-8).mean(),
            tied=mask[m].sum(-1).mean()))


def make(X,V):
    return np.concatenate([X,V,(X[...,None]*V[...,None,:]).reshape(*X.shape[:-1],-1)],axis=-1)


def one(ds,features,y,attr,held,other,tag,rows,predictions):
    # features and y have dimensions task x split x feature or candidate.
    groups=np.array(list(map(origin,ds)))
    shape=y.shape
    X=np.broadcast_to(features[:,:,None,:],shape+(features.shape[-1],))
    M=np.broadcast_to(attr,shape+(attr.shape[-1],))
    ID=np.broadcast_to(np.eye(len(attr)),shape+(len(attr),))
    variants={'data':X,'operator':M,'static':make(X,M),'identity':make(X,ID)}
    if other:
        F=np.broadcast_to(other['probe'],shape+(other['probe'].shape[-1],))
        variants.update({'function':make(X,F),'joint':make(X,np.concatenate([M,F],axis=-1))})
        for k in ('approx','pilot'):
            variants[k]=np.concatenate([variants['joint'],other[k][...,None]],axis=-1)
    for fold,tr,te in cvfolds(groups):
        for kind,hold in held.items():
            known=np.setdiff1d(np.arange(shape[-1]),hold)
            a=y[tr][:,:,known]
            z=y[te][:,:,hold]
            assert not set(known)&set(hold) and not set(groups[tr])&set(groups[te])
            for key,m in variants.items():
                b=m[te][:,:,hold]
                p=predict(m[tr][:,:,known],b,a,groups[tr])
                evaluate(rows,tag,key,ds,kind,te,z,p,fold)
                if key in ('joint','static'):
                    q=predict(m[tr],b,y[tr],groups[tr])
                    evaluate(rows,tag,key+'_known',ds,kind,te,z,q,fold)
                if (tag=='paper' and key=='static') or (tag=='single' and key=='joint'):
                    for i,j in enumerate(te):
                        for s in range(shape[1]):
                            for idx,k in enumerate(hold):
                                predictions.append(dict(section=tag,dataset=ds[j],fold=fold,split=s,family=kind,
                                  index=k,observed=z[i,s,idx],predicted=np.clip(p[i,s,idx],0,100)))
            if other:
                for k in ('approx','pilot'):
                    # Direct ranking; no calibrated absolute value, handle it separately.
                    raw=-other[k][te][:,:,hold]
                    evaluate(rows,tag,k+'_rank',ds,kind,te,z,50.+raw,fold)
                    for row in rows[-len(te):]:
                        row.update(mae=np.nan,bias=np.nan,within1=np.nan)


def conditions(data,delta,features,F,rows):
    # Each fold uses the same known anchor pairs. Exclude the entire target family
    # as candidates AND as part of any training pair or triple.
    ds=DEVELOPMENT
    groups=np.array(list(map(origin,ds)))
    for name,hold in HIDDEN.items():
        ai=np.array([i for i,p in enumerate(PAIRS) if not set(p)&set(hold)])
        pair=np.array(PAIRS)[ai]
        choices=OPTIONS[ai]
        unseen=np.isin(choices,hold)
        assert len(ai)==36 and (unseen.sum(1)==3).all()
        assert set(pair.flat).isdisjoint(hold) and set(choices[~unseen]).isdisjoint(hold)
        def subset(v,flag):
            n=3 if flag else 7
            idx=np.array([np.flatnonzero(z==flag) for z in unseen])
            assert idx.shape==(36,n)
            return v[:,:,ai[:,None],idx]
        def variant(flag):
            ids=choices[unseen==flag].reshape(36,-1)
            s=(len(ds),2,*ids.shape)
            d=np.broadcast_to(data[:,:,None,None,:],s+(data.shape[-1],))
            anchor=np.broadcast_to(OPS[pair].mean(1)[:,None,:],s+(OPS.shape[1],))
            op=np.broadcast_to(OPS[ids],anchor.shape)
            form=np.concatenate([op,anchor,op*anchor],axis=-1)
            probe=np.broadcast_to(F[ids],s+(F.shape[-1],))
            dist=np.linalg.norm(F[ids]-F[pair].mean(1)[:,None,:],axis=-1)
            dist=np.broadcast_to(dist[...,None],s+(1,))
            u=np.concatenate([d,form,probe,dist],axis=-1)
            f=subset(features,flag)
            return {'data':d,'structure':np.concatenate([d,form],axis=-1),'joint':u,
                    'approx':np.concatenate([u,f[...,:-1]],axis=-1),
                    'pilot':np.concatenate([u,f],axis=-1)}
        x,v=variant(False),variant(True)
        a,b=subset(delta,False),subset(delta,True)
        for fold,tr,te in cvfolds(groups):
            for k in x:
                p=predict(x[k][tr],v[k][te],a[tr],groups[tr])
                evaluate(rows,'gain',k,ds,name,te,b[te],p,fold,False)
            evaluate(rows,'gain','zero',ds,name,te,b[te],np.zeros_like(b[te]),fold,False)
            p=-v['pilot'][te,...,-1]
            evaluate(rows,'gain','pilot_rank',ds,name,te,b[te],p,fold,False)
            for row in rows[-len(te):]:
                row.update(mae=np.nan,bias=np.nan,within1=np.nan)
        print('excluded',name,flush=True)


def literature(data,rows,predictions):
    methods=pd.read_csv(HERE/'literature_operators.csv')
    refs=references()
    attrs=methods.attributes.str.get_dummies(sep=' ')
    hidden={key:block.index.to_numpy() for key,block in methods.groupby('group')}
    out=[]
    info=[]
    for i,d in enumerate(DEVELOPMENT):
        if not np.isclose(data[i,0,1],0): # log channels = 0 for univariate
            continue
        val={}
        for name in methods.method:
            table=refs['uv',name]
            val[name]=100*float(table.loc[d,'0']) if d in table.index else np.nan
        info.append(dict(dataset=d,group=origin(d),n=len([x for x in val.values() if np.isfinite(x)])))
        if np.isfinite(list(val.values())).all():
            out.append(dict(dataset=d,group=origin(d),index=i,**val))
    df=save(out,'13/literature')
    save(info,'13/coverage')
    assert not set(df.dataset)-set(DEVELOPMENT)
    print('published tasks',len(df),'groups',df.group.nunique())
    x=data[df['index']].mean(1,keepdims=True)
    y=df[methods.method].values[:,None,:]
    one(df.dataset.tolist(),x,y,attrs.values.astype(float),hidden,None,'paper',rows,predictions)


def summary(rows,preds):
    df=save(rows,'13/tasks')
    save(preds,'13/predictions')
    metrics=['mae','bias','within1','avg','ceiling','pick','regret','exact','tied']
    g=df.groupby(['section','model','group'])[metrics].mean().groupby(['section','model']).mean()
    print(save(g.reset_index(),'13/means')[['section','model','mae','regret']].round(3).to_string(index=False))
    save(df.groupby(['section','model','family','group'])[metrics].mean().groupby(['section','model','family']).mean().reset_index(),'13/families')
    tests=[]
    for name,b in df.groupby('section'):
        for value in ('mae','regret'):
            for leave in ['all']+sorted(b.family.unique()):
                sub=b if leave=='all' else b[b.family!=leave]
                cols=sub.pivot_table(index=['dataset','group'],values=value,columns='model').reset_index()
                for key in [k for k in cols.columns if k not in ('dataset','group','data')]:
                    tests.append(dict(section=name,metric=value,omitted=leave,**contrast(cols,'data',key)))
    save(tests,'13/tests')


if __name__=='__main__':
    z,acc,approx,pilot,delta,f=numbers()
    F=artificial()
    rows,pred=[],[]
    literature(z,rows,pred)
    one(DEVELOPMENT,z,acc,OPS,HIDDEN,dict(probe=F,approx=approx,pilot=pilot),'single',rows,pred)
    conditions(z,delta,f,F,rows)
    summary(rows,pred)
