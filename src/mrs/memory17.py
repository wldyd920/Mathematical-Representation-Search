"""Memory diagnostic, paired within each qualifying development task."""
import sys
import time
import json
import numpy as np
import pandas as pd
from tasks import RES,save,digest
from scale_tasks import DIR,DEVELOPMENT,sample,cached
from expand17 import restore,fit_bank,BUDGETS
from circuits import mix,FAMILIES,solve,ALPHA
from routing import route,screen_errors,subset
from forecast import aggregate
from project import project
from stats_mrs import contrast


def unit():
    rows=[]
    rng=np.random.default_rng(1704)
    for n in [8,48,180]:
        Y=np.eye(3)[np.arange(n)%3]
        for p in [0,1,12,300]:
            a=rng.normal(size=(n,p))
            a-=a.mean(0)
            a/=np.sqrt(max(1,p))
            q=rng.normal(size=(17,p))/np.sqrt(max(1,p))
            K=a@a.T
            z=project(K,K,Y,report=True)
            w=np.linalg.solve(a.T@a+ALPHA*np.eye(p),a.T@(Y-Y.mean(0)))
            expect=q@w+Y.mean(0)
            out=z.predict(q@a.T)
            diff=float(np.max(abs(out-expect)))
            assert diff<1.e-7
            eq=np.arange(n)[::2]
            pi=project(K[eq][:,eq],K[:,eq],Y)
            A=a[eq]
            u,s,Vh=np.linalg.svd(A,full_matrices=False)
            basis=Vh[s>1.e-6].T
            U=a@basis
            mu=U.mean(0)
            U-=mu
            sol=np.linalg.solve(U.T@U+ALPHA*np.eye(U.shape[1]),U.T@(Y-Y.mean(0)))
            alt=(q@basis-mu)@sol+Y.mean(0)
            other=float(np.max(abs(pi.predict(q@A.T)-alt)))
            assert other<1.e-7
            rows.append(dict(n=n,dim=p,full=diff,projected=other,rank=pi.rank))
    return rows


def measure(d):
    x,Y,v,t,meta=sample(d)
    n=len(x)
    rows=[]
    def record(config,key,p,m,rank,secs):
        q=p.argmax(1)
        c=int((q==t).sum())
        rows.append(dict(dataset=d,group=meta['group'],config=config,mode=key,fit=n,test=len(t),
              m=m,rank=rank,correct=c,acc=100*c/len(t),hash=digest(q),seconds=secs))
    for k in ['wide','base']:
        bank,_,y,t2=restore(d,k)
        assert np.array_equal(Y,y) and np.array_equal(t,t2)
        g=aggregate(bank,Y,k)
        record(k,'full',g.predict(Y),n,n,None)
        for m in [96,192,384]:
            if n<=m:
                continue
            ii=subset(y.argmax(1),m,1704)
            tic=time.perf_counter()
            h=project(g.k[ii][:,ii],g.k[:,ii],Y)
            record(k,'project_full',h.predict(g.l[:,ii]),m,h.rank,time.perf_counter()-tic)
            if m!=192:
                continue
            start=time.perf_counter()
            rest=np.setdiff1d(np.arange(n),ii)
            z=fit_bank(x[ii],np.concatenate((x[rest],v)),BUDGETS[k])[0]
            z=aggregate(z,Y[ii],k)
            record(k,'subset',z.predict(Y[ii])[len(rest):],m,m,None)
            features=np.empty((n,m))
            features[ii]=z.k
            features[rest]=z.l[:len(rest)]
            model=project(z.k,features,Y)
            p=model.predict(z.l[len(rest):])
            record(k,'project_subset',p,m,model.rank,time.perf_counter()-start)
    return rows


def summary(z):
    all_rows=[];diff=[]
    for config in ['wide','base']:
        for m in [96,192,384]:
            a=z[(z.fit>max(192,m))&(z.config==config)&((z.m==m)|(z['mode']=='full'))]
            df=a.pivot(index=['dataset','group'],columns='mode',values='acc').reset_index()
            assert not df.isna().any().any()
            for col in df.columns[2:]:
                all_rows.append(dict(config=config,m=m,mode=col,datasets=len(df),groups=df.group.nunique(),
                              mean=df.groupby('group')[col].mean().mean(),task_mean=df[col].mean()))
            pairs=[('project_full','full')]
            if m==192:
                pairs+=[('project_subset','subset'),('project_subset','full'),('project_subset','project_full')]
            for i,j in pairs:
                diff.append(dict(config=config,m=m,**contrast(df,i,j)))
    k=save(all_rows,'17/memory_summary')
    print(k[k.m==192].round(4).to_string(index=False))
    s=save(diff,'17/memory_contrasts')
    print(s[['config','m','left','right','group_mean','low','high']].round(4).to_string(index=False))


if __name__=='__main__':
    save(unit(),'17/memory_checks','%.14g')
    s=pd.read_csv(RES/'17/scale_splits.csv')
    a=[]
    for i,d in enumerate(s[s.fit>192].dataset):
        a.extend(cached('memory',d,measure))
        print('memory',i+1,d,flush=True)
    z=save(a,'17/memory')
    main=pd.read_csv(RES/'17/scale.csv').set_index(['dataset','policy'])
    for r in z[z['mode']=='full'].itertuples():
        assert r.hash==main.loc[(r.dataset,r.config),'hash']
    summary(z)
