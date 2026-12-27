"""Do fixed estimates follow specific tasks, over and above a general recipe order?"""
import numpy as np
import pandas as pd
from lock18 import verify,RECIPES
from score18 import rd
from tasks import RES,save
from stats_mrs import interval
from performance18 import FORECASTS

SEED=18028


def agreement(pred,truth):
    """Row i is a target task. Column j is the unchanged forecast for task j."""
    n=truth.shape[1]
    assert pred.shape==truth.shape and n==8
    i,j=np.triu_indices(n,1)
    g=truth[:,i]-truth[:,j]
    z=pred[:,i]-pred[:,j]
    a=np.sign(g)
    b=np.where(abs(z)<1.e-9,0.,np.sign(z))
    return a,b,np.sum((b==0),axis=1)


def matrix(a,b,mask):
    n=mask.sum(1)
    which=n>0
    z=((a*mask)@b.T)[np.ix_(which,which)]
    return 50.*(1.+z/n[which,None]),which


def attribution(A):
    # A[i,j] scores forecast j on observed recipe outcomes i.
    # The permutation mean is analytic. Preserve pairs under the task bootstrap.
    n=len(A)
    assert np.isfinite(A).all() and A.shape==(n,n)
    center=A.mean()
    observed=np.trace(A)/n
    r=np.random.default_rng(SEED)
    ix=r.permuted(np.broadcast_to(np.arange(n),(20000,n)),axis=1)
    simulated=A[np.arange(n)[None,:],ix].mean(1)
    lo,hi=np.quantile(simulated,[.025,.975])
    r=np.random.default_rng(1209)
    ids=r.integers(0,n,(10000,n))
    # w[i,j] gives the frequency of task j (jointly as a target and forecast).
    w=np.array([np.bincount(row,minlength=n) for row in ids])/n
    obs=w@np.diag(A)
    null=((w@A)*w).sum(1)
    l,h=np.quantile(obs-null,[.025,.975])
    return dict(n=n,observed=observed,random_pair_mean=center,alignment=observed-center,
            bootstrap_low=l,bootstrap_high=h,permutation_low=lo,permutation_high=hi,
            permutation_sample_mean=simulated.mean())


def sealed():
    base=rd('test_comparison').query('pool=="sealed"').sort_values('group')
    assert len(base)==base.group.nunique()==30
    counts=base[[s+'_correct' for s in RECIPES]].to_numpy()
    test=base.test.to_numpy()
    trial=rd('estimates')
    screen=rd('error_summary').set_index('method')
    scores=rd('forecast_summary').query('scope=="sealed"').set_index('method')
    i,j=np.triu_indices(8,1)
    gap=abs(counts[:,i]-counts[:,j])
    table=[];details=[];pooled=[]
    for name in FORECASTS:
        p=trial.pivot(index='dataset',columns='recipe',values=name).loc[base.dataset,list(RECIPES)].to_numpy()
        a,b,ties=agreement(p,counts)
        for k,mask in [('rank',gap>0),('rank_halfpp',gap*200>=test[:,None]),('rank_two',gap>=2)]:
            A,subset=matrix(a,b,mask)
            stats=attribution(A)
            assert abs(stats['observed']-screen.loc[name,k])<1.e-6
            table.append(dict(method=name,metric=k,**stats))
            if k=='rank':
                # These row summaries permit independent recalculation of the point estimate.
                for ix,d in enumerate(base.dataset.to_numpy()[subset]):
                    details.append(dict(method=name,dataset=d,real=A[ix,ix],random=A[ix].mean(),
                           ties=int(ties[subset][ix]),eligible=mask[subset][ix].sum()))
        actual=counts*100./test[:,None]
        top=actual[:,p.argmax(1)]
        x=attribution(top)
        assert abs(x['observed']-scores.loc[name,'accuracy'])<1.e-6
        table.append(dict(method=name,metric='choice',**x))
        if name=='mean':
            assert abs(x['alignment'])<1.e-7
        for ix,d in enumerate(base.dataset):
            pooled.append(dict(method=name,dataset=d,group=base.group.iloc[ix],picked=top[ix,ix]))
    z=save(table,'18/alignment','%.14g')
    save(details,'18/alignment_tasks','%.14g')
    print(z[z.metric.isin(['rank','choice'])].iloc[:,:8].round(3).to_string(index=False))
    return pd.DataFrame(pooled)


def development():
    # Original, out-of-source training-only predictions. The archive used fewer digits here.
    data=pd.read_csv(RES/'17/forecast.csv')
    data=data[data['mode'].isin(['static','mixed','paper','pilot','mean','landmark'])]
    names=sorted(data['mode'].unique())
    assert len(names)==6
    entries=[]
    for name in names:
        q=data[data['mode']==name]
        assert len(q)==150*8 and q.group.nunique()==88
        def grid(key):
            return q.pivot(index='dataset',columns='recipe',values=key).loc[:,list(RECIPES)]
        raw=grid('value')
        v=raw.to_numpy()
        p=grid('pred').to_numpy()
        a,b,_=agreement(p,v)
        scores,subset=matrix(a,b,a!=0)
        hit=np.full(len(v),np.nan)
        hit[subset]=scores.diagonal()
        chosen=q[q.chosen==1].set_index('dataset').loc[raw.index]
        assert len(chosen)==150
        for i,d in enumerate(raw.index):
            entries.append(dict(method=name,dataset=d,group=chosen.group.iloc[i],picked=chosen.value.iloc[i],
                                rank=hit[i],eligible=int((a[i]!=0).sum())))
    return pd.DataFrame(entries)


def rank_and_choice(s):
    train=development()
    save(train,'18/alignment_development','%.14g')
    tasks=rd('alignment_tasks')
    s=s.merge(tasks.rename(columns={'real':'rank'})[['method','dataset','rank']],
              on=['method','dataset'],validate='one_to_one')
    rows=[]
    for name,t in [('development',train),('sealed',s)]:
        for z in ['rank','picked']:
            q=t.groupby(['group','method'])[z].mean().unstack()
            for l,r in [('mixed','static'),('paper','static'),('pilot','static'),('pilot','mean')]:
                a=q[[l,r]].dropna()
                d=a[l]-a[r]
                v,w=interval(d)
                rows.append(dict(phase=name,metric=z,left=l,right=r,n=len(d),
                        first=a[l].mean(),second=a[r].mean(),difference=d.mean(),low=v,high=w,
                        wins=int((d>1.e-7).sum()),losses=int((d<-1.e-7).sum()),
                        ties=int((abs(d)<=1.e-7).sum())))
    z=save(rows,'18/alignment_effects','%.14g')
    print(z[z.left=='mixed'].round(3).to_string(index=False))


def check():
    v=np.arange(8);x=np.array([v,v[::-1]])
    a,b,_=agreement(x,x)
    z,_=matrix(a,b,a!=0)
    assert np.allclose(z,np.eye(2)*100)
    r=attribution(z)
    assert np.isclose(r['alignment'],50.) and r['observed']==100
    a,b,_=agreement(x*0,x)
    z,_=matrix(a,b,a!=0)
    assert (z==50).all() and attribution(z)['alignment']==0


if __name__=='__main__':
    check()
    verify()
    rank_and_choice(sealed())
