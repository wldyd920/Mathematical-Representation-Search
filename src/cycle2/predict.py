"""Grouped prediction tests. No target-paper lookup on evaluation groups."""
from bank import OUT, ROOT, POOLS, BASE, VIEWS, group, W, save, np, pd, itertools
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import rankdata

def load():
    meta=pd.read_csv(OUT/'profiles.csv').set_index('dataset')
    t=pd.read_csv(OUT/'trials.csv')
    t['acc']=100*t.correct/t.n
    y=t.pivot(index='dataset',columns='mask',values='acc').loc[meta.index]
    assert len(y)==48 and y.shape[1]==1023 and y.notna().all().all()
    return meta,y
def buckets(groups):
    for b in np.array_split(np.random.default_rng(506).permutation(sorted(set(groups))),5):
        te=np.isin(groups,b)
        yield np.where(~te)[0],np.where(te)[0]
def mean(values,g):
    return pd.DataFrame(values).groupby(np.array(g)).mean().mean().values
def paper():
    d=pd.read_csv(OUT/'effects.csv',dtype={'paper':str})
    d=d[d.table==1]
    p=d.pivot(index='dataset',columns='after',values='delta_pp')
    p['raw_PPV']=0
    for v in ['diff','mix']:
        for op in POOLS[1:]:p[v+'_'+op]+=p[v+'_PPV']
    return p[[v+'_'+o for v in VIEWS for o in POOLS]]
def gap(y,p,k=2):
    if p is None:
        return y.max()-np.mean([max(x) for x in itertools.combinations(y,k)])
    top=np.argsort(-p,kind='stable')[:k]
    return y.max()-y[top].max()
def centered(y):
    return y-y.mean(-1,keepdims=True)
def ci(x):
    x=np.asarray(x)
    r=np.random.default_rng(915)
    return np.percentile(r.choice(x,(10000,len(x))).mean(1),[2.5,97.5])
def network(X,Y,tr,te,traincols,testcols):
    a=X[tr][:,traincols]
    b=X[te][:,testcols]
    y=centered(Y[tr][:,traincols])
    reg=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=4,random_state=582,n_jobs=1)
    reg.fit(a.reshape(-1,a.shape[-1]),y.ravel())
    return reg.predict(b.reshape(-1,b.shape[-1])).reshape(b.shape[:2])
def tensors(m):
    probes=pd.read_csv(OUT/'probes.csv')
    p=np.stack([probes.pivot(index='dataset',columns='branch',values=c).loc[m.index].values for c in ['nearest','alignment','norm','trace']],-1)
    w=W[BASE-1]
    xx=m['length rough peaks turn centroid drift fit classes majority'.split()].values
    formula=np.column_stack([w[:,:5]+w[:,5:],w[:,:5].sum(1),w[:,5:].sum(1),(w>0).sum(1)])
    F=np.broadcast_to(formula,(len(m),)+formula.shape)
    D=np.concatenate([F,np.repeat(xx[:,None,:],len(w),1)],2)
    P=np.concatenate([D,w@p],2)
    return dict(formula=F,context=D,probe=P)
def activation():
    df=pd.read_csv(OUT/'effects.csv',dtype={'paper':str})
    names=['relu','gelu','mish','elu']
    a=df[df.change=='activation'].copy()
    a['op']=a.after.str.lower()
    a=a[a.op.isin(names)]
    prior=a.groupby(['paper','op']).delta_pp.mean().unstack().mean().reindex(names,fill_value=0).values
    old=pd.read_csv(ROOT/'results/phase05/trials.csv')
    y=old[old.steps==32].pivot_table(index='dataset',columns='activation',values='accuracy')[names]
    gs=np.array([group(d) for d in y.index])
    rows=[]
    for tr,te in buckets(gs):
        pred=mean(y.values[tr],gs[tr])
        for i in te:
            z=y.values[i]
            rows.append(dict(dataset=y.index[i],group=gs[i],own=gap(z,pred),paper=gap(z,prior),random=gap(z,None),
                             **{n:z[j]-z[0] for j,n in enumerate(names)}))
    save(rows,'activation_check')
    tab=a.groupby(['paper','op']).delta_pp.agg(['size','mean','min','max']).reset_index()
    save(tab,'activation_source')
    print('activation',pd.DataFrame(rows).groupby('group').mean(numeric_only=True).mean().round(3).to_dict())
def main():
    activation()
    m,t=load()
    po=paper()
    pgrp=np.array([group(d) for d in po.index])
    Y=t[BASE].values
    g=m.group.values
    X=tensors(m)
    rows=[]; left=[]; predictions=[]
    rng=np.random.default_rng(795)
    for fold,(tr,te) in enumerate(buckets(g)):
        use=~np.isin(pgrp,g[te])
        assert not (set(pgrp[use]) & set(g[te]))
        b=centered(mean(po.values[use],pgrp[use]))
        a=centered(mean(Y[tr],g[tr]))
        c=.5*(a+b)
        shuffled=np.array([.5*(a+mean(np.array([rng.permutation(v) for v in centered(po.values[use])]),pgrp[use])) for _ in range(100)])
        dic={name:network(x,Y,tr,te,np.arange(15),np.arange(15)) for name,x in X.items()}
        order=rng.permutation(np.unique(g[tr]))
        for f in [.25,.5]:
            sub=tr[np.isin(g[tr],order[:round(len(order)*f)])]
            dic['probe'+str(round(100*f))]=network(X['probe'],Y,sub,te,np.arange(15),np.arange(15))
        for pos,i in enumerate(te):
            v=Y[i]
            row=dict(dataset=m.index[i],group=g[i],fold=fold,n=m.valid.iloc[i],best=v.max(),
                     random=gap(v,None),fixed=gap(v,np.arange(15)*-1),D=np.mean([gap(v,s) for s in shuffled]))
            for key,p in dict(A=a,B=b,C=c,**{k:val[pos] for k,val in dic.items()}).items():
                row[key]=gap(v,p)
                r=0 if np.ptp(v)<1e-8 or np.ptp(p)<1e-8 else np.corrcoef(rankdata(v),rankdata(p))[0,1]
                predictions.append(dict(dataset=m.index[i],method=key,picks=' '.join(map(str,BASE[np.argsort(-p,kind='stable')[:2]])),
                    rankcorr=r,relative_mae=abs(centered(p)-centered(v)).mean(),gap=row[key]))
            rows.append(row)
        for fam in range(5):
            pool=np.arange(15)
            test=pool[pool%5==fam]
            train=pool[pool%5!=fam]
            preds=network(X['probe'],Y,tr,te,train,test)
            for j,i in enumerate(te):
                v=Y[i,test]
                left.append(dict(dataset=m.index[i],group=g[i],heldout=POOLS[fam],random=gap(v,None,1),
                    probe=gap(v,preds[j],1),mix=max(v)-v[2]))
    save(left,'unseen')
    save(rows,'regrets')
    save(predictions,'predictions')
    df=pd.DataFrame(rows)
    summary=[]
    for sub,part in [('all',df),('n>=10',df[df.n>=10])]:
        scores=part.groupby('group').mean(numeric_only=True)
        for key in scores.columns[3:]:
            gains=scores.A-scores[key]
            lo,hi=ci(gains)
            summary.append(dict(scope=sub,method=key,groups=len(scores),gap=scores[key].mean(),
                                gain_over_A=gains.mean(),low=lo,high=hi))
    save(summary,'selection')
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print('unseen',pd.DataFrame(left).groupby('group').mean(numeric_only=True).mean())
    print('random-C',ci((df.random-df.C).groupby(df.group).mean()))
if __name__=='__main__':main()
