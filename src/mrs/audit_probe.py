"""Checks the predictions, recomputes accuracy, identifies unsupported sample claims."""
from tasks import np,pd,RES,CACHE,origin,save,truth
from probe12 import ALL,STAGE,LOCKED
from stats_mrs import interval
from itertools import combinations


def main():
    f=pd.read_csv(RES/'12/test_metrics.csv')
    tests=pd.read_csv(RES/'12/test_comparison.csv')
    p=pd.read_csv(RES/'12/test_public.csv')
    contrasts=pd.read_csv(RES/'12/test_contrasts.csv')
    assert tests.dataset.nunique()==34 and (tests.pool=='probe').sum()==30
    assert len(tests)==len(ALL)
    assert np.allclose(f.accuracy,100*f.correct/f.n,atol=1.e-7)
    rows=[]
    for d in ALL:
        y=truth(d)
        r=tests[tests.dataset==d].iloc[0]
        u=f[f.dataset==d]
        assert u.method.nunique()==len(u)
        with np.load(STAGE/(d+'.npz'),allow_pickle=False) as z:
            for o in u.itertuples():
                assert int((z['classes'][z[o.method]]==y).sum())==o.correct
                assert o.clean_n==(~z['overlap']).sum()
                assert abs(o.accuracy-r[o.method])<1.e-7
            for method in ('fixed','legacy','corrected','pilot','stop','random','full'):
                a=z['classes'][z['mrs12']]==y
                b=z['classes'][z[method]]==y
                rows.append(dict(dataset=d,group=origin(d),pool=r.pool,method=method,
                         both=int((a&b).sum()),gain=int((a&~b).sum()),loss=int((~a&b).sum()),
                         neither=int((~a&~b).sum())))
        raw=p[(p.dataset==d)&(p.status=='direct')].accuracy
        assert len(raw)==r.public_n
        if not raw.empty:
            assert abs(raw.max()-r.best)<1.e-6
        assert r.mrs12_pick.count('|')==2 and r.full_pick.count('|')==11
    save(rows,'12/paired_decisions')
    a=tests[tests.pool=='probe']
    cols=['mrs12','fixed','pilot','legacy','corrected','stop','full','random']
    out=[]
    for k in cols:
        delta=(a[k]-a.fixed).groupby(a.group).mean()
        lo,hi=interval(delta)
        speed=(a.full_s/a[k+'_s'])
        ratios=np.log(speed).groupby(a.group).mean()
        reg=np.exp(interval(ratios))
        w=(a[k]-a.best).dropna()
        out.append(dict(method=k,mean=a[k].mean(),groups=a.groupby('group')[k].mean().mean(),
            gap=delta.mean(),low=lo,high=hi,median_s=a[k+'_s'].median(),speed=speed.median(),
            group_speed=np.exp(ratios.mean()),speed_lower=reg[0],speed_upper=reg[1],
            reference_tasks=len(w),wins=(w>1.e-6).sum(),ties=(w.abs()<1.e-6).sum(),losses=(w< -1.e-6).sum()))
    df=save(out,'12/test_summary')
    print(df[['method','mean','groups','gap','low','high','speed','wins','ties']].round(3).to_string(index=False))
    print('exact duplicates',a.overlap.sum(),'in',(a.overlap>0).sum())
    print('group count',a.group.nunique(),'total test',a.test.sum(),'correct',a.mrs12_correct.sum())
    for c in contrasts[contrasts.scope=='primary'].itertuples():
        x=(a.mrs12-a[c.right]).groupby(a.group).mean().mean()
        assert abs(x-c.group_mean)<1.e-5


if __name__=='__main__':
    main()
