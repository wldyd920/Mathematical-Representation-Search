"""Exploratory 12: how much of the recommendation gap is due to proxy fidelity?"""
from tasks import np,pd,save,CACHE,DEVELOPMENT,NAMES,internal,sample,time,origin,digest
from context import kernels,approx,summary_proxies
from effects import path,SEEDS,PAIRS,OPTIONS,EX,representative,ridge,build,average,GROUPS
from operators import Gram
from stats_mrs import contrast
from scipy.stats import rankdata

PATH = CACHE/'pilots-v1'
PATH.mkdir(exist_ok=True)
P = np.array(PAIRS)


def risks(grams,Y,anchor=None):
    ks = np.stack([g.k for g in grams])
    pair = np.empty_like(ks)
    if anchor is not None:
        pair = (ks+ks[anchor].sum(0))/3
    def one(k):
        _,e = ridge(k,k[:1],Y,press=True)
        return (e*e).sum(1).mean()
    return np.array([one(k) for k in ks]),np.array([one(k) for k in pair]) if anchor is not None else None


def approx_bank(x,Y):
    z,idx = approx(x,Y)
    a = kernels(summary_proxies(z,case_aligned=True))
    proxy = [representative(Gram(k,k[:1],k.diagonal()[:1]).scale()) for k in a]
    return proxy,Y[idx]


def pilot_bank(x,Y):
    take = sample(Y,max(32,Y.shape[1]))
    z = x[take]
    return [representative(build(k,z,z[:1])) for k in NAMES], Y[take]


def run(d,seed):
    file=PATH/f'{d}-{seed}.npz'
    if file.exists():
        return
    x,Y,v,test,meta = internal(d,seed)
    with np.load(path(d,seed),allow_pickle=False) as z:
        assert digest(x)==z['xhash']
        exact = [Gram(k,k[:1],k.diagonal()[:1]) for k in z['K'].astype(float)]
        result = dict(accuracy=100*z['correct']/len(test),val=len(test))
    for nm,f in [('approx',approx_bank),('pilot',pilot_bank),('full',lambda x,y:(exact,Y))]:
        start=time.perf_counter()
        bank,lab = f(x,Y)
        result[nm+'_time']=time.perf_counter()-start
        result[nm+'_n']=len(lab)
        result[nm+'_single']=risks(bank,lab)[0]
        risk=[]
        for g in GROUPS[78:]:
            K = average([bank[i] for i in g]).k
            _,e = ridge(K,K[:1],lab,press=True)
            risk.append((e*e).sum(1).mean())
        result[nm+'_triple']=risk
    with file.with_suffix('.part').open('wb') as f:
        np.savez(f,**result)
    file.with_suffix('.part').replace(file)


def corr(a,b):
    x,y=(rankdata(w,axis=-1)-.5*(a.shape[-1]+1) for w in (a,b))
    return ((x*y).sum(-1)/np.maximum(1e-8,np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1))).mean()


def summary():
    rows,policies=[],[]
    fix=PAIRS.index(tuple(sorted([NAMES.index('motif'),NAMES.index('blocks')])))
    for d in DEVELOPMENT:
        one=[]
        for seed in SEEDS:
            with np.load(PATH/f'{d}-{seed}.npz',allow_pickle=False) as s:
                one.append({k:s[k] for k in s.files})
        for a,b,seed in zip(one,one[::-1],SEEDS):
            u,v=a['accuracy'][EX],b['accuracy'][EX]
            best=u.max(1)
            regret=best-u[np.arange(66),v.argmax(1)]
            stats=dict(dataset=d,group=origin(d),seed=seed,n=a['val'].item(),step=100/a['val'].item(),
                       split_rho=corr(u,v),other_best_regret=regret.mean(),random=(best-u.mean(1)).mean(),
                       best_repeat=(abs(regret)<1.e-8).mean(),ties=(u==best[:,None]).sum(1).mean())
            for nm in ('approx','pilot','full'):
                loss=a[nm+'_single'][OPTIONS]
                trip=a[nm+'_triple'][EX-78]
                stats[nm+'_n']=a[nm+'_n'].item()
                stats[nm+'_seconds']=a[nm+'_time'].item() if nm!='full' else np.nan
                stats[nm+'_rank']=corr(loss,a['full_single'][OPTIONS])
                stats[nm+'_pair_rank']=corr(trip,a['full_triple'][EX-78])
                for k,value in [('single',loss),('triple',trip)]:
                    win=u[np.arange(len(u)),value.argmin(1)]
                    policies.append(dict(dataset=d,group=origin(d),seed=seed,model=nm+'_'+k,
                        regret=(best-win).mean(),rank=corr(u,-value),gain=(win-a['accuracy'][12:78]).mean(),
                        fixed_pair_acc=win[fix],fraction_no_loss=(win>=a['accuracy'][12:78]-1e-9).mean()))
            rows.append(stats)
    df=save(rows,'12/stability')
    q=save(policies,'12/pilot_tasks')
    print(df.groupby('group').mean(numeric_only=True).mean().round(3).to_dict())
    print(df.groupby(pd.cut(df.n,[0,20,60,100]),observed=True)[['split_rho','other_best_regret','random','ties']].mean())
    g=q.groupby(['model','group']).mean(numeric_only=True).groupby('model').mean().drop(columns='seed')
    print(save(g.reset_index(),'12/pilot_summary').round(3).to_string(index=False))
    t=q.pivot_table(index=['dataset','group'],columns='model',values='regret').reset_index()
    save([contrast(t,m,'full_triple') for m in g.index if m!='full_triple'],'12/pilot_contrasts')


if __name__=='__main__':
    for i,d in enumerate(DEVELOPMENT):
        for seed in SEEDS:
            run(d,seed)
        print(i+1,d,flush=True)
    summary()
