"""Swap the source of the 47 context values in an otherwise frozen transfer evaluation."""
from shared import WORK,OUT,table,save,np,pd,shafile,seedof
from scipy.stats import kendalltau,t
from threadpoolctl import threadpool_limits
from cross24 import choose
from feedback import SEEDS,restore
from predictor import predict,torch
from policy import UNIVERSE,CODES

ARMS=('A','D')
METRICS=['both','sampler','ranker','upper','tau','mae','same']


def assemble():
    grid=pd.read_csv(OUT/'24/grid.csv.gz')
    given=table('24/crossed').set_index(['seed','arm','dataset'])
    forecast=table('24/all_candidates').set_index(['seed','arm','dataset'])
    states=table('24/state').set_index(['seed','arm','experience'])
    tasks=sorted(grid.dataset.unique())
    assert len(tasks)==20 and len(grid)==20*len(CODES)
    ctx=table('24/context').set_index('dataset').loc[tasks].to_numpy(dtype='f4')
    scores={}
    for d in tasks:
        f=grid.loc[grid.dataset==d].sort_values('index')
        assert list(f.program)==list(CODES)
        scores[d]=100*f.hits.to_numpy()/f.n.to_numpy()
    rows=[]
    for seed in SEEDS:
        for arm in ARMS:
            src=WORK/'replay24-v2'/f'{arm}_{seed}_18.npz'
            assert shafile(src)==states.loc[(seed,arm,18),'archive']
            pred,gen=restore(src)
            probs=[gen.probabilities(z)[0] for z in ctx]
            estimates=[predict(pred,z,UNIVERSE)[0] for z in ctx]
            for i,d in enumerate(tasks):
                acc=scores[d]
                g=np.random.default_rng(seedof((seed,d,'cross24'))).gumbel(size=(512,len(UNIVERSE)))
                pools=[choose(g,p) for p in probs]

                def ids(src_pool,src_rank):
                    pool=pools[src_pool]
                    r=estimates[src_rank][:,1][pool]
                    return pool[np.arange(len(pool)),np.argmax(r,axis=1)]

                original=ids(i,i)
                for j,donor in enumerate(tasks):
                    both=ids(j,j)
                    tau=kendalltau(estimates[j][:,1],acc).statistic
                    r=dict(seed=seed,arm=arm,dataset=d,donor=donor,
                           both=acc[both].mean(),sampler=acc[ids(j,i)].mean(),
                           ranker=acc[ids(i,j)].mean(),upper=acc[pools[j]].max(1).mean(),
                           tau=tau if np.isfinite(tau) else 0.,
                           mae=abs(100*estimates[j][:,0]-acc).mean(),same=(both==original).mean())
                    if i==j:
                        a=given.loc[(seed,arm,d)]
                        b=forecast.loc[(seed,arm,d)]
                        assert np.allclose([r[name] for name in METRICS],
                             [a['mean']]*3+[a.upper,b.tau,b.mae,1],atol=2.e-8,rtol=0)
                    rows.append(r)
            print('verified original context',seed,arm,len(tasks),flush=True)
    return save('24/match_matrix',rows)


def delta(x):
    n=len(x)
    return np.trace(x)/n-(x.sum()-np.trace(x))/(n*(n-1))


def analyze(df):
    # A row and its column are a single experimental unit. Leave both out together.
    cells=df.groupby(['arm','dataset','donor'])[METRICS].mean()
    rows=[]
    gen=np.random.default_rng(244718)
    idx=np.arange(20)
    perms=gen.random((100000,20)).argsort(axis=1)
    for key in METRICS:
        matrices={a:cells.loc[a,key].unstack('donor').sort_index().sort_index(axis=1) for a in ARMS}
        matrices['D-A']=matrices['D']-matrices['A']
        for name,frame in matrices.items():
            assert frame.shape==(20,20) and list(frame.index)==list(frame.columns)
            x=frame.to_numpy()
            truth=delta(x)
            loo=np.array([delta(x[i!=idx][:,i!=idx]) for i in idx])
            radius=t.ppf(.975,len(idx)-1)*loo.std(ddof=0)*np.sqrt(len(idx)-1)
            pvalue=None
            if key=='both':
                # Permute the association under exchangeability, including fixed points.
                diff=(x[idx,perms].mean(axis=1)-x.mean())*len(x)/(len(x)-1)
                pvalue=(1+np.count_nonzero(abs(diff)>=abs(truth)-1.e-11))/(len(diff)+1)
            rows.append(dict(metric=key,arm=name,matched=x.diagonal().mean(),
                other=x[~np.eye(len(x),dtype=bool)].mean(),delta=truth,
                low=truth-radius,high=truth+radius,loo_min=loo.min(),loo_max=loo.max(),
                min_excludes=frame.index[loo.argmin()],max_excludes=frame.index[loo.argmax()],
                permutation_p=pvalue))
    out=pd.DataFrame(rows)
    raw=out.permutation_p.dropna().sort_values()
    out['holm']=np.minimum(1,(raw*np.arange(len(raw),0,-1)).cummax())
    print(save('24/match_summary',out)[['metric','arm','matched','other','delta','low','high','holm']].round(5).to_string(index=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        analyze(assemble())
