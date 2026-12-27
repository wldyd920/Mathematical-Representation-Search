"""Convex mixtures fitted on training residuals. Interpret weights conditional on the pool."""
from compose import (np,pd,DEV,data,decode,CACHE,OUT,time,save,metric)
import os,psutil

def peak():
    m=psutil.Process(os.getpid()).memory_info()
    return getattr(m,'peak_wset',m.rss)/2**20

def simplex(v):
    u=np.sort(v)[::-1]
    t=(np.cumsum(u)-1.)/np.arange(1,len(v)+1)
    return np.maximum(v-t[np.where(u>t)[0][-1]],0.)

def fit_weights(pool,penalties=(0.,.1,1.)):
    losses=np.array([z.loss for z in pool])
    best=max(float(losses.min()),1.e-15)
    prior=np.exp(-20*(losses-losses.min())/best)
    prior/=prior.sum()
    r=np.stack([z.residual.ravel() for z in pool])
    g=(r@r.T)/(best*r.shape[1])
    # Remove the constant component of the Hessian on the simplex.
    a=g-g.mean(0)-g.mean(1)[:,None]+g.mean()
    b=g.mean(1)-g.mean()
    lipschitz=max(1.e-12,np.linalg.eigvalsh(a)[-1])
    result={}
    for penalty in penalties:
        w=prior.copy()
        z=w.copy()
        h=a+penalty*np.eye(len(a))
        c=b-penalty*prior
        for i in range(1,3001):
            nxt=simplex(z-(h@z+c)/(lipschitz+penalty))
            diff=nxt-w
            z=nxt+(i-1.)/(i+2.)*diff
            w=nxt
            if i%25==0:
                grad=h@w+c
                if w@grad-grad.min()<1.e-8:break
        grad=h@w+c
        result[f'mix{penalty:g}']=w,i,w@grad-grad.min()
    return result

def predict(pool,w):
    return sum(a*z.scores for a,z in zip(w,pool) if a>0)

def detail(d,name,pool,w):
    return [dict(dataset=d,rule=name,formula=pool[i].formula,alpha=pool[i].alpha,
                 weight=w[i],loss=pool[i].loss) for i in np.argsort(-w) if w[i]>0]

def main():
    rows=[];spec=[]
    for d in DEV:
        _,_,_,test=data(d)
        pool=decode(CACHE/(d+'_e.npz'))
        start=time.perf_counter()
        rules=fit_weights(pool)
        w=np.zeros(len(pool));w[np.argsort([z.loss for z in pool])[:5]]=0.2
        rules['top5']=w,0,0
        elapsed=time.perf_counter()-start
        row=dict(dataset=d,mix_s=elapsed,peak_MiB=peak())
        for name,(weights,it,gap) in rules.items():
            row[name]=metric(predict(pool,weights),test)
            row[name+'_eff']=1/(weights@weights)
            row[name+'_gap']=gap
            row[name+'_steps']=it
            spec.extend(detail(d,name,pool,weights))
        rows.append(row)
    f=pd.read_csv(OUT/'e.csv')[['dataset','C','D','E']].merge(pd.DataFrame(rows))
    save(f,'f');save(spec,'f_weights')
    cols=['C','D','E','top5','mix0','mix0.1','mix1']
    print(f[['dataset',*cols]].round(2).to_string(index=False))
    print(pd.concat([f[cols].mean(),f.loc[f.dataset!='Handwriting',cols].mean()],axis=1))
    print(f.filter(regex='eff|_s$').mean(),f.filter(regex='gap|MiB').max())
if __name__=='__main__':main()
