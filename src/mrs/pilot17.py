"""Stage 17.1. Compare analytic gate, empirical residual pairing and small pilots."""
from design15 import (FAMILIES,filepath,DEVELOPMENT,SEEDS,RES,CACHE,np,pd,digest,
                       save,origin,internal,decode,contrast,json,time,build)
from circuits import mix
from routing import subset,from_risks,describe_errors,route,screen_errors
from stacking import simplex

DIR=CACHE/'pilot17-v1'
DIR.mkdir(exist_ok=True)


def validate():
    rng=np.random.default_rng(1741)
    tests=0
    worst=0.
    for p in [1,2,3,4,5,7]:
        for k in range(45):
            s=np.exp(rng.uniform(-1.5,1.5,p))
            rho=(1.,0.,-1./max(1,p-1),rng.uniform(-1./max(1,p-1),1.))[k%4]
            w=from_risks(s,rho)
            C=np.diag(s*s)*(1-rho)+rho*np.outer(s,s)
            ref=simplex(C)
            worst=max(worst,float(np.max(abs(w-ref))))
            np.testing.assert_allclose(w,ref,atol=1.e-8)
            tests+=1
    for p in [4,32,128,1024]:
        s=rng.lognormal(size=p)
        w=from_risks(s,.5)
        gradient=.56*s*s*w+.5*s*(s@w)
        assert min(gradient-w@gradient)>-1.e-9 and min(w)>=0 and abs(w.sum()-1.)<1.e-8
    np.testing.assert_allclose(from_risks([0.,0.,1.],.9),[.5,.5,0])
    return dict(exact=tests,max_error=worst,kkt=4,zero=1)


def run_one(d,seed,old):
    p=DIR/f'{d}-{seed}.json'
    if p.exists():
        return json.loads(p.read_text())
    x,Y,v,t,meta=internal(d,seed)
    with np.load(filepath(d,seed),allow_pickle=False) as z:
        g=decode(z,'out_')
        assert np.array_equal(z['truth'],t)
    E=screen_errors(g,Y)
    s,rho=describe_errors(E)
    rows=[]
    def log(name,w,r,fit,extra=0.):
        ix=np.flatnonzero(w>0)
        bank=list(g.values())
        q=mix([bank[k] for k in ix],w[ix])
        pred=q.predict(Y).argmax(1)
        hit=int((pred==t).sum())
        rows.append(dict(dataset=d,group=origin(d),seed=seed,policy=name,n=len(t),train=len(Y),
                 pilot_rows=fit,extra_s=extra,correct=hit,acc=100*hit/len(t),rho=r,
                 paths=len(ix),hash=digest(pred),**{'w_'+k:float(a) for k,a in zip(FAMILIES,w)}))
        return hit
    assert log('all',from_risks(s,rho),rho,len(x))==old.loc['common','correct']
    for k in ['equal','paired']:
        w=old.loc[k,['w_'+a for a in FAMILIES]].values.astype(float)
        assert log(k,w,rho,len(x))==old.loc[k,'correct']
    for r in [0.,.5,.75,.90,.95]:
        log('fixed'+str(r),from_risks(s,r),r,len(x))
    log('R',np.array([1.,0.,0.,0.]),0.,0)
    log('RH',np.array([.5,.5,0.,0.]),0.,0)
    log('best2',route(E,maximum=2),rho,len(x))
    for n in [48,96]:
        start=time.perf_counter()
        ix=subset(Y.argmax(1),n)
        if len(ix)==len(x):
            errors=E
            elapsed=0.
        else:
            pilot,_=build(x[ix],x[ix[:1]])
            errors=screen_errors(pilot,Y[ix])
            elapsed=time.perf_counter()-start
        _,r=describe_errors(errors)
        log('pilot'+str(n),route(errors),r,len(ix),elapsed)
        log('top'+str(n),route(errors,maximum=2),r,len(ix),elapsed)
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(rows,allow_nan=False))
    tmp.replace(p)
    return rows


def main():
    save([validate()],'17/analytic_tests',precision='%.17g')
    h=pd.read_csv(RES/'15/paired.csv',float_precision='round_trip').set_index(['dataset','seed','mode']).sort_index()
    rr=[]
    for i,d in enumerate(DEVELOPMENT):
        for seed in SEEDS:
            rr+=run_one(d,seed,h.loc[(d,seed)])
        if (i+1)%10==0:
            print('pilot',i+1,flush=True)
    z=pd.DataFrame(rr)
    # Active paths at prediction are not the number of full paths paid for.
    # A pilot which consumed all rows already computed all four views.
    z['paid_full']=np.where(z.pilot_rows==z.train,4,z.paths)
    save(z,'17/pilot')
    assert len(z)==4500
    w=z.pivot(index=['dataset','group','seed','train'],columns='policy',values='acc').reset_index()
    matches=z.groupby(['policy','group'])[['acc','paths','paid_full']].mean().groupby('policy').mean()
    print(save(matches.reset_index(),'17/pilot_means').round(3).to_string(index=False))
    records=[]
    for n in [0,48,96]:
        a=w[w.train>n]
        for k in matches.index:
            if k!='all':
                records.append(dict(train_gt=n,**contrast(a,k,'all')))
    c=save(records,'17/pilot_contrasts')
    print(c[c.train_gt==0][['left','group_mean','low','high']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
