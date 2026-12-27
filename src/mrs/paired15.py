"""Source-balanced negative controls for the information in residual inner products."""
from design15 import (FAMILIES,Signals,banks,DIR,filepath,DEVELOPMENT,SEEDS,RES,np,pd,digest,
                       save,origin,internal,decode,contrast,json,time)
from circuits import mix
from stacking import errors,simplex
from scipy.optimize import minimize

ROOT=DIR/'paired'
ROOT.mkdir(exist_ok=True)


def products(e):
    v=e.reshape(len(e),-1)
    return v@v.T/e.shape[1]


def common_covariance(C):
    s=np.sqrt(np.maximum(1.e-12,np.diag(C)))
    denom=np.outer(s,s)
    rho=(C/denom)[np.triu_indices(len(s),1)].mean()
    return rho*denom+(1-rho)*np.diag(np.diag(C))


def shuffle(E,y,rng):
    a=E.copy()
    for c in np.unique(y):
        ix=np.flatnonzero(y==c)
        for i in range(len(E)):
            a[i,ix]=E[i,rng.permutation(ix)]
    return products(a)


def constrained(M):
    m=M+.06*np.diag(np.diag(M))+1.e-12*np.eye(len(M))
    z=minimize(lambda w:w@m@w,np.ones(len(M))/len(M),jac=lambda w:2*m@w,
          method='SLSQP',bounds=[(0.,1.)]*len(M),
          constraints=dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(len(w))),
          options={'ftol':1.e-12,'maxiter':300})
    assert z.success,z.message
    return z.x


def cross(x,Y):
    y=Y.argmax(1)
    rng=np.random.default_rng(1503)
    folds=np.full(len(y),-1)
    offset=0
    for c in np.unique(y):
        ix=rng.permutation(np.flatnonzero(y==c))
        if len(ix)<2:
            continue
        folds[ix]=(offset+np.arange(len(ix)))%3
        offset=(offset+len(ix))%3
    pred=np.zeros((len(FAMILIES),len(Y),Y.shape[1]))
    mask=folds>=0
    for fold in np.unique(folds[mask]):
        tr,te=folds!=fold,folds==fold
        assert set(y[tr])==set(y) and not np.any(tr&te)
        sig=Signals().fit(x[tr])
        gs=banks(sig.transform(x[tr]),sig.transform(x[te]))
        pred[:,te]=[gs[k].predict(Y[tr]) for k in FAMILIES]
    return mask,(Y[None]-pred)[:,mask]


def run_one(d,s,base):
    path=ROOT/f'{d}-{s}.json'
    if path.exists():
        return json.loads(path.read_text())
    x,Y,v,t,meta=internal(d,s)
    with np.load(filepath(d,s),allow_pickle=False) as f:
        g=decode(f,'out_')
        assert np.array_equal(t,f['truth'])
    C,E,acc=errors(g,Y)
    w=simplex(C)
    check=constrained(C)
    gap=float(abs(w-check).max())
    assert gap<.0001,gap
    rng=np.random.default_rng(s)
    Q=np.mean([shuffle(E,Y.argmax(1),rng) for _ in range(8)],axis=0)
    np.testing.assert_allclose(np.diag(C),np.diag(Q),atol=1.e-10)
    started=time.perf_counter()
    keep,cross_err=cross(x,Y)
    seconds=time.perf_counter()-started
    choices=dict(paired=w,diagonal=simplex(np.diag(np.diag(C))),common=simplex(common_covariance(C)),
                 shuffled=simplex(Q),rotated=np.roll(w,1),equal=np.ones(4)/4)
    if keep.any():
        choices['eligible']=simplex(products(E[:,keep]))
        choices['refitted']=simplex(products(cross_err))
    rows=[]
    for name,a in choices.items():
        p=mix(list(g.values()),a).predict(Y)
        correct=int((p.argmax(1)==t).sum())
        if name=='paired':
            assert base['hash']==digest(p.argmax(1)) and base.correct==correct
        rows.append(dict(dataset=d,group=origin(d),seed=s,mode=name,fit=len(Y),eligible=int(keep.sum()),
                  n=len(t),correct=correct,acc=100*correct/len(t),w_gap=gap,l1=float(abs(w-a).sum()),
                  covariance_gap=float(np.max(abs(C-Q))),cross_seconds=seconds,
                  **{'w_'+k:float(r) for k,r in zip(FAMILIES,a)}))
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(rows,allow_nan=False))
    tmp.replace(path)
    return rows


def main():
    previous=pd.read_csv(RES/'15/ablation.csv').query("policy=='stack_early'").set_index(['dataset','seed'])
    rows=[]
    for i,d in enumerate(DEVELOPMENT):
        for seed in SEEDS:
            rows+=run_one(d,seed,previous.loc[(d,seed)])
        if (i+1)%10==0:
            print('cross-fit',i+1,flush=True)
    z=save(rows,'15/paired')
    w=z.pivot_table(index=['dataset','group','seed'],columns='mode',values='acc').reset_index()
    results=[]
    for a,b in [('paired',k) for k in ['equal','diagonal','common','shuffled','rotated']]+[
                    ('refitted','eligible'),('refitted','equal')]:
        data=w.dropna(subset=[a,b])
        item=contrast(data,a,b)
        for key in [a,b]:
            item[key+'_acc']=data.groupby('group')[key].mean().mean()
        item['splits']=len(data)
        results.append(item)
    print(save(results,'15/paired_contrasts')[['left','right','datasets','splits','group_mean','low','high']].round(4).to_string(index=False))
    print(z.groupby('mode').l1.mean(),z.w_gap.max(),z.cross_seconds.median())


if __name__=='__main__':
    main()
