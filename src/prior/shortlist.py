"""Predict a short list first, then materialize only those feature families."""
from inputs import np,pd,OUT,time,labels
from learn import family,design,forest
from library import NAMES,sketch,build
from compose import average,solve_grid,Fit,ALPHAS
from mix import predict,fit_weights,detail

def solve(formula,g,y,params=None):
    loss,a,e,dual,mu=solve_grid(g.k,y,ALPHAS)
    if params is not None:params[formula]=(dual,mu)
    return Fit(formula,'prior',a,loss,e,g.l@dual+mu)

def views(name,g,y,params=None):
    return [solve(tag+'('+name+')',kernel,y,params)
            for tag,kernel in [('lin',g),('rad',g.rbf()),('cos',g.norm()),('quad',g.quad())]]

def ensemble(bank,y,basic=None,params=None):
    candidates=[]
    if basic is None:basic={k:views(k,g,y,params) for k,g in bank.items()}
    ordered=sorted(bank,key=lambda k:(min(f.loss for f in basic[k]),k))
    for k in ordered:candidates.extend(basic[k])
    for count in sorted({2,3,len(ordered)}):
        group=ordered[:count]
        candidates.extend(views('+'.join(group),average([bank[k] for k in group]),y,params))
    a,b=ordered[:2]
    candidates.append(solve(a+'*'+b,bank[a].multiply(bank[b]).center(),y,params))
    w,_,gap=fit_weights(candidates,(.1,))['mix0.1']
    assert np.isfinite(w).all() and abs(w.sum()-1.)<1e-8
    return predict(candidates,w),candidates,w,gap

class Prior:
    def __init__(self,exclude=()):
        history=pd.read_csv(OUT/'history.csv')
        train=history.loc[~history.group.isin({family(s) for s in exclude})]
        self.sources=sorted(train.dataset.unique())
        self.model=forest().fit(design(train),train.quality)
        self.fixed=train.groupby('op').quality.mean().reindex(NAMES).to_numpy()

    def rank(self,x,y,rule='prediction'):
        if rule=='full':return list(NAMES),np.zeros(len(NAMES))
        if rule=='fixed':p=self.fixed
        elif rule=='prediction':p=self.model.predict(sketch(x,y))
        else:raise ValueError('Unrecognized ranking rule')
        order=np.argsort(-p,kind='stable')
        return [NAMES[i] for i in order],p[order]

    def score(self,x,y,v,k,rule='prediction'):
        start=time.perf_counter()
        order,rank=self.rank(x,y,rule)
        chosen=order[:k] if rule!='full' else order
        mid=time.perf_counter()
        bank={name:build(name,x,v) for name in chosen}
        end=time.perf_counter()
        scores,candidates,w,gap=ensemble(bank,y)
        stop=time.perf_counter()
        assert np.isfinite(scores).all()
        info=dict(chosen='|'.join(chosen),families=len(chosen),forms=len(candidates),
                  rank_s=mid-start,features_s=end-mid,solve_s=stop-end,core_s=stop-start,
                  leading=candidates[np.argmax(w)].formula,gap=gap)
        return scores,info,detail('input',rule,candidates,w),list(zip(order,rank))
