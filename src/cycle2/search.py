"""Train-only analytic deletion residuals, with an auditable brute-force check."""
from bank import (np,pd,OUT,CACHE,W,BASE,POOLS,solve,time,features,kernel,score,labels,split,unique,
                  group,manifests,fetch,save)
from predict import ci,load
from scipy.optimize import minimize
CACHE2=CACHE.parent/'mrs2-kernels'
CACHE2.mkdir(exist_ok=True)
def press(k,y,alpha=.1):
    n=len(k)
    r=solve(k+alpha*n*np.eye(n),np.eye(n),assume_a='pos',check_finite=False)
    v=r.sum(0)
    p=r-np.outer(v,v)/v.sum()
    return p@y/p.diagonal()[:,None]
def combine(e):
    m=len(e)
    gram=e.reshape(m,-1)@e.reshape(m,-1).T/e.shape[1]
    q=gram+.05*np.eye(m)
    r=minimize(lambda w:w@q@w,np.full(m,1/m),jac=lambda w:2*q@w,method='SLSQP',
       bounds=[(0.,1.)]*m,constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(m)},
       options={'ftol':1e-10,'maxiter':200})
    assert r.success
    return r.x
def mixed(k,l):
    return (k[:5]+k[5:])/2,(l[:5]+l[5:])/2
def dot(w,k):return (w@k.reshape(len(w),-1)).reshape(k.shape[1:])
def fast(k,l,Y):
    e=np.array([press(a,Y) for a in k])
    w=combine(e)
    result=score(dot(w,k),dot(w,l),Y)
    votes=dot(w,np.array([score(a,b,Y) for a,b in zip(k,l)]))
    return w,result,votes
def audit():
    x=np.random.default_rng(612).normal(size=(17,8))
    y=labels(np.arange(17)%3)
    k=x@x.T
    e=press(k,y)
    for j in range(len(k)):
        a=np.arange(len(k))!=j
        # An unpenalised intercept requires recomputing the feature mean after deletion.
        z=x-x[a].mean(0)
        expected=y[j]-score(z[a]@z[a].T,z[j]@z[a].T,y[a],.1*17/16)
        np.testing.assert_allclose(e[j],expected,atol=1e-10)
def gramdata(row):
    x,y=unique(*fetch(row))
    i,j=split(y)
    Y=labels(y[i]);t=np.searchsorted(np.unique(y[i]),y[j])
    a,cuts=features(x[i])
    b,_=features(x[j],cuts)
    kl=[kernel(u,v)[:2] for u,v in zip(a,b)]
    k,l=[np.stack(seq) for seq in zip(*kl)]
    np.savez(CACHE2/(row.file[:-9]+'.npz'),k=k,l=l,Y=Y,t=t)
    return k,l,Y,t
def accuracy(pred,t):return 100*np.mean(pred.argmax(1)==t)
def report(df,cols,base):
    m=df.groupby('group')[cols].mean()
    for col in cols:
        delta=m[col]-m[base]
        print(col,round(m[col].mean(),3),round(delta.mean(),3),np.round(ci(delta),3),sum(delta>1e-8),sum(delta<-1e-8))
def main():
    audit()
    m,trials=load()
    rows=[]
    for row in manifests().itertuples():
        name=row.file[:-9]
        start=time.perf_counter()
        k,l,Y,t=gramdata(row)
        tick=time.perf_counter()
        w,p,v=fast(*mixed(k,l),Y)
        mid=time.perf_counter()
        loss=[]; error=[]
        for weights in W:
            e=press(dot(weights,k),Y)
            loss.append(np.mean(e**2))
            error.append(np.mean((Y-e).argmax(1)!=Y.argmax(1)))
        end=time.perf_counter()
        mask=np.argmin(loss)+1
        a=trials.loc[name]
        check=accuracy(score(dot(W[mask-1],k),dot(W[mask-1],l),Y),t)
        assert abs(a[mask]-check)<1e-7
        rows.append(dict(dataset=name,group=group(name),press_mask=mask,error_mask=np.argmin(error)+1,
          single=a[1],mix=a[33],all=a[1023],random=a.mean(),best=a.max(),press=check,
          error=a[np.argmin(error)+1],weighted=accuracy(p,t),votes=accuracy(v,t),
          bank_s=tick-start,combine_s=mid-tick,enumerate_s=end-mid,**dict(zip(POOLS,w))))
        if len(rows)%12==0:print('completed',len(rows),flush=True)
    save(rows,'search')
    df=pd.DataFrame(rows)
    report(df,'single mix all random best press error weighted votes'.split(),'mix')
    print(df[['bank_s','combine_s','enumerate_s']].sum())
if __name__=='__main__':main()
