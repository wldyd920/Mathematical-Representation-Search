"""Do equal operator multisets suffice to choose the more accurate executable program?"""
from collections import Counter
from itertools import combinations,product
from threadpoolctl import threadpool_limits
from shared import WORK,OUT,np,pd,table,save,shafile
from programs import Program
from policy import UNIVERSE,INDEX,CODES,KNOWN
from feedback import restore,SEEDS
from predictor import predict,pack,torch
from inference import contrast


def layouts():
    left,right=[],[]
    for (u,v),(a,b),j,h in product(combinations(range(4),2),combinations(range(4),2),(1,2),range(4)):
        l=Program(4*u+a,4*v+b,j,h)
        r=Program(4*u+b,4*v+a,j,h)
        assert Counter(t[0] for t in l.instructions())==Counter(t[0] for t in r.instructions())
        left.append(INDEX[l])
        right.append(INDEX[r])
    assert len(set(left+right))==576
    return np.array(left),np.array(right)


def build():
    grid=pd.read_csv(OUT/'24/grid.csv.gz')
    tasks=sorted(grid.dataset.unique())
    assert len(tasks)==20
    ctx=table('24/context').set_index('dataset').loc[tasks].to_numpy(dtype='f4')
    prior=table('22/measurements')
    lookup=prior[prior.seen==1].groupby('program').accuracy.mean().to_dict()
    observed=table('24/feedback')
    states=table('24/state').set_index(['seed','arm','experience'])
    left,right=layouts()
    a=np.array([CODES[i] for i in left])
    b=np.array([CODES[i] for i in right])
    trained=set(CODES[i] for i in KNOWN)|set(observed[observed.arm=='D'].program)
    unknown=~np.isin(a,list(trained))&~np.isin(b,list(trained))
    single=lambda i:[INDEX[Program(k,-1,0,UNIVERSE[i].head)] for k in UNIVERSE[i].paths]
    p,q=np.array([single(i) for i in left]),np.array([single(i) for i in right])
    history=np.array([lookup.get(c,np.nan) for c in CODES])
    baseline=history[p].mean(1)-history[q].mean(1)
    assert np.isfinite(baseline).all()
    actual=[]
    for d in tasks:
        z=grid[grid.dataset==d].sort_values('index')
        assert list(z.program)==CODES and z.n.nunique()==1
        actual.append(z.hits.to_numpy())
    graphs=pack([p.graph() for p in UNIVERSE])
    detail=[]
    for seed in SEEDS:
        for arm in ('A','D'):
            src=WORK/'replay24-v2'/f'{arm}_{seed}_18.npz'
            assert shafile(src)==states.loc[(seed,arm,18),'archive']
            model,_=restore(src)
            with torch.no_grad():
                h=model.enc(*graphs).numpy()
                distances=np.linalg.norm(h[left]-h[right],axis=1)
            est=predict(model,ctx,UNIVERSE)
            for i,d in enumerate(tasks):
                vals=est[i]
                r=vals[:,1]
                diff=actual[i][left]-actual[i][right]
                n=int(grid.loc[grid.dataset==d,'n'].iloc[0])
                detail.append(pd.DataFrame(dict(seed=seed,arm=arm,dataset=d,
                          left=a,right=b,unknown=unknown,embedding_distance=distances,
                          hit_diff=diff,n=n,rank_gap=r[left]-r[right],
                          estimate_gap=vals[left,0]-vals[right,0],
                          single_gap=r[p].mean(1)-r[q].mean(1),history_gap=baseline)))
    raw=pd.concat(detail,ignore_index=True)
    assert len(raw)==34560
    raw.to_csv(OUT/'21/series_pairs.csv.gz',index=False,float_format='%.17g',lineterminator='\n',
               compression=dict(method='gzip',mtime=0,compresslevel=6))
    return raw


def analyze(raw):
    distances=raw.drop_duplicates(['arm','seed','left','right'])
    h=distances.groupby(['arm','seed']).embedding_distance.agg(['min','median','max']).reset_index()
    h['distinguishable']=distances.assign(ok=distances.embedding_distance>1.e-6).groupby(['arm','seed']).ok.sum().values
    save('21/series_distances',h)
    rows=[]
    for (d,seed,arm),data in raw.groupby(['dataset','seed','arm']):
        for key,f in [('all',data),('gap2',data[abs(data.hit_diff)>=2]),('unknown',data[data.unknown])]:
            truth=f.hit_diff.to_numpy()
            ok=truth!=0
            for method in ('bag','history','single','rank','estimate'):
                gap=np.zeros(len(f)) if method=='bag' else f[method+'_gap'].to_numpy()
                sign=np.where(abs(gap)<=1.e-6,0.,np.sign(gap))
                credit=(np.sign(truth)*sign+1)/2
                rows.append(dict(dataset=d,seed=seed,arm=arm,group=key,method=method,pairs=len(f),
                           decided=int(ok.sum()),draws=int((sign[ok]==0).sum()),
                           accuracy=100*credit[ok].mean() if ok.any() else np.nan,
                           regret=(100*(1-credit)*abs(truth)/f.n.to_numpy()).mean() if len(f) else np.nan))
    u=save('21/series_sources',rows)
    group=['group','dataset','arm','method']
    avg=u.groupby(group)[['pairs','decided','draws','accuracy','regret']].mean().reset_index()
    desc=avg.groupby(['group','arm','method'])[['accuracy','regret','pairs','decided','draws']].mean().reset_index()
    save('21/series_summary',desc)
    print(desc[desc.group=='all'].round(4).to_string(index=False))
    tests=[]
    for key,f in avg.groupby('group'):
        for outcome in ['accuracy','regret']:
            v=f.pivot(index='dataset',columns=['arm','method'],values=outcome).dropna()
            if not len(v):
                continue
            for arm,method in [('D','bag'),('D','history'),('D','single'),('D','estimate'),('A','rank')]:
                for cov in ([.95,.975] if outcome=='accuracy' and key=='all' and method in ('bag','history') else [.95]):
                    tests.append(dict(group=key,outcome=outcome,control=arm+'_'+method,
                                      **contrast(v['D','rank'],v[arm,method],coverage=cov)))
    save('21/series_tests',tests)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        analyze(build())
