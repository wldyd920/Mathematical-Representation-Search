"""Scale a common time-series design. All comparisons use identical outer rows."""
from scale_tasks import SEED,sample,cached,DEVELOPMENT,digest,save,DIR
from tasks import RES,np,pd,time
from circuits import Features,Kernel,rbf,mix
from routing import route,subset,screen_errors
from signals import Budget,FAMILIES,Signals
from frequency import spectrum
from stats_mrs import contrast,holm
import json
import gc
import sys

BUDGETS={'base':Budget(),'long':Budget(width=1024),
         'wide':Budget(width=1024,dilations=8,filters=84,cuts=4,groups=24,
                       projections=32,channels=12,depth=4)}
PATH=DIR/'grams'
PATH.mkdir(exist_ok=True)


def fit_bank(x,v,budget,with_freq=False):
    costs=[]
    start=time.perf_counter()
    sig=Signals(budget).fit(x)
    costs.append(dict(branch='setup',fit_s=time.perf_counter()-start,eval_s=0.,width=0))
    bank={}; diagonal={}
    for k in [*FAMILIES,*(['C'] if with_freq else [])]:
        def trans(z):
            return spectrum(z) if k=='C' else sig.transform(z,[k])[k]
        tic=time.perf_counter()
        a=Features.fit(trans(x))
        K=a.train@a.train.T
        tr=time.perf_counter()
        b=a.apply(trans(v))
        bank[k]=Kernel(K,b@a.train.T)
        diagonal[k]=np.sum(b*b,axis=1)
        costs.append(dict(branch=k,fit_s=tr-tic,eval_s=time.perf_counter()-tr,width=a.train.shape[1]))
        del a,b
    return bank,diagonal,costs


def estimated(bank,Y):
    return route(screen_errors(bank,Y))


def radial(bank,diag,bw=1.):
    return {k:mix([b,rbf(b,b.k.diagonal(),diag[k],bw)]) for k,b in bank.items()}


def take(bank,keys):
    return {k:bank[k] for k in keys}


def run_one(d):
    x,Y,v,t,meta=sample(d)
    rows=[]; timings=[]; states={}
    def report(tag,bank,how='estimate',weights=None):
        tic=time.perf_counter()
        if weights is None:
            if how=='equal':
                weights=np.ones(len(bank))/len(bank)
            elif how=='constant':
                weights=route(screen_errors(bank,Y),rho=.9)
            else:
                weights=estimated(bank,Y)
        sel=time.perf_counter()-tic
        pred=mix(list(bank.values()),weights).predict(Y)
        assert np.isfinite(pred).all()
        p=pred.argmax(1)
        n=int((p==t).sum())
        r=dict(dataset=d,group=meta['group'],n=len(v),fit=len(x),policy=tag,
               correct=n,acc=100*n/len(t),hash=digest(p),elapsed=time.perf_counter()-tic,
               route_s=sel,active=int((weights>1.e-8).sum()),**{'w_'+k:float(a) for k,a in zip(bank,weights)})
        rows.append(r)
        return weights
    for name,b in BUDGETS.items():
        bank,diag,cost=fit_bank(x,v,b,with_freq=name=='wide')
        timings.extend(dict(dataset=d,group=meta['group'],config=name,**r) for r in cost)
        h=take(bank,FAMILIES)
        base=report(name,h)
        report(name+'_R',take(h,'R'),'equal')
        report(name+'_RH',take(h,'RH'),'equal')
        report(name+'_equal',h,'equal')
        report(name+'_constant',h,'constant')
        if name in ['wide','base']:
            for k,g in bank.items():
                states[name+k+'K']=g.k
                states[name+k+'L']=g.l
                states[name+k+'D']=diag[k]
        if name=='wide':
            report('wide_C',bank)
            report('C',take(bank,'C'),'equal')
            report('wide_radial',radial(h,diag))
            report('wide_radial_C',radial(bank,diag))
            ii=subset(Y.argmax(1),96)
            if len(ii)==len(x):
                e=screen_errors(h,Y)
            else:
                small,_,prices=fit_bank(x[ii],x[ii[:1]],b)
                timings.extend(dict(dataset=d,group=meta['group'],config='pilot',**r) for r in prices)
                e=screen_errors(small,Y[ii])
            report('wide_top2',h,weights=route(e,maximum=2))
    path=PATH/f'{d}.npz'
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez(f,Y=Y,t=t,**states)
    tmp.replace(path)
    return dict(meta=meta,records=rows,cost=timings)


def restore(d,variant='wide'):
    with np.load(PATH/f'{d}.npz',allow_pickle=False) as f:
        keys='RHQXC' if variant=='wide' else 'RHQX'
        h={k:Kernel(f[variant+k+'K'],f[variant+k+'L']) for k in keys}
        diag={k:f[variant+k+'D'] for k in keys}
        return h,diag,f['Y'],f['t']


def summarize(tasks):
    z=save([item for a in tasks for item in a['records']],'17/scale')
    cost=save([item for a in tasks for item in a['cost']],'17/scale_timing')
    t=save([a['meta'] for a in tasks],'17/scale_splits')
    assert len(t)==150 and len(z)==150*20
    w=z.pivot(index=['dataset','group'],columns='policy',values='acc').reset_index()
    baseline=pd.read_csv(RES/'17/mrh.csv')
    assert set(t.dataset)==set(baseline.dataset)
    for k in ['tr','va','xhash','vhash','yhash','thash']:
        assert t.set_index('dataset')[k].sort_index().equals(baseline.set_index('dataset')[k].sort_index())
    w=w.merge(baseline[['dataset','acc']].rename(columns={'acc':'mrh'}),on='dataset',validate='1:1')
    m=w.groupby('group').mean(numeric_only=True).mean()
    avg=pd.DataFrame(dict(policy=m.index,source_mean=m.values,dataset_mean=w[m.index].mean().values))
    print(save(avg.sort_values('source_mean',ascending=False),'17/scale_means').round(3).to_string(index=False))
    pairs=[('wide','base'),('wide','mrh'),('long','base'),('wide','long'),('base','mrh'),
           ('wide','wide_R'),('wide','wide_RH'),('wide','wide_equal'),('wide','wide_constant'),
           ('wide_C','wide'),('wide_radial','wide'),('wide_radial_C','wide_C'),
           ('wide_radial_C','wide_radial'),('wide_top2','wide')]
    out=[contrast(w,a,b) for a,b in pairs]
    for k,p in zip(out[:2],holm([a['sign_p'] for a in out[:2]])):
        k['holm']=p
        k['pass_primary']=bool(k['group_mean']>=.5 and k['low']>0 and p<.05)
    print(save(out,'17/scale_contrasts')[['left','right','group_mean','low','high','holm']].round(3).to_string(index=False))


if __name__=='__main__':
    records=[]
    for i,d in enumerate(DEVELOPMENT):
        start=time.perf_counter()
        result=cached('extended',d,run_one)
        records.append(result)
        print(i+1,d,round(time.perf_counter()-start,2),flush=True)
        gc.collect()
    if 'compute' not in sys.argv:
        summarize(records)
