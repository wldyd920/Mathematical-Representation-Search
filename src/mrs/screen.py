"""Deploy a stage 12 recommendation. Only selected full kernels can reach the solver."""
from tasks import np,pd,labels,NAMES,origin,FIXED,RES,inputs
from effects import PAIRS,OPTIONS,representative,average,ridge
from context import describe
from regress import design
from shrinkage import TREES,predict_tree
from diagnose import PAIR
from library import sketch,build
from shortlist import ensemble
from pilots import pilot_bank,risks
from learn import forest,design as hist_x
from time import perf_counter

ANCHORS = [NAMES[k] for k in PAIRS[PAIR]]
assert set(ANCHORS)=={'blocks','motif'}


def shortlist_history(hist,x,Y,aligned):
    p = hist.predict(sketch(x,Y,case_aligned=aligned))
    return [NAMES[i] for i in np.argsort(-p,kind='stable')[:3]]


def old_rankers(group):
    out={}
    for key,src in [('legacy',inputs.OUT/'history.csv'),('corrected',RES/'12/aligned_history.csv')]:
        h = pd.read_csv(src)
        h = h[h.dataset.map(origin)!=group]
        assert len(h) and group not in set(h.dataset.map(origin))
        out[key]=forest().fit(hist_x(h),h.quality)
    return out


def stratified(y,n=512,seed=1250):
    m=len(y)
    if m<=n:
        return np.arange(m)
    rng=np.random.default_rng(seed)
    k,inv,sizes=np.unique(y,return_inverse=True,return_counts=True)
    if len(k)>n:
        raise ValueError('fewer rows than classes')
    budget = (sizes-1)/max(1,m-len(k))*(n-len(k))
    counts = 1+np.floor(budget).astype(int)
    residual = np.argsort(-(budget-np.floor(budget)),kind='stable')
    counts[residual[:n-counts.sum()]]+=1
    ix = np.concatenate([rng.permutation(np.flatnonzero(inv==i))[:count] for i,count in enumerate(counts)])
    assert len(ix)==n and len(set(y[ix]))==len(k)
    return rng.permutation(ix)


def utility(tree,x,Y,bank):
    g=average([representative(bank[k]) for k in ANCHORS])
    _,e=ridge(g.k,g.l[:1],Y,press=True)
    desc=describe(x,Y,e[None],[PAIRS[PAIR]],OPTIONS[PAIR:PAIR+1])
    cov=design(desc,TREES)
    p=predict_tree(tree,cov)[0]
    option=OPTIONS[PAIR][np.argmax(p[:,1])]
    return NAMES[option],p[np.argmax(p[:,1])]


def run(method,A,labels_raw,V,models,rand):
    t=perf_counter()
    ix=stratified(labels_raw)
    x=A[ix]
    Y=labels(labels_raw[ix])
    p0=perf_counter()
    predicted=np.full(4,np.nan)
    extra=0
    bank={}
    if method=='full':
        chosen=list(NAMES)
    elif method=='fixed':
        chosen=list(FIXED)
    elif method=='random':
        chosen=list(rand)
    elif method in ('legacy','corrected'):
        chosen=shortlist_history(models[method],x,Y,method=='corrected')
    elif method=='pilot':
        probes,lab=pilot_bank(x,Y)
        extra=len(lab)
        _,v=risks(probes,lab,list(PAIRS[PAIR]))
        opts=OPTIONS[PAIR]
        chosen=ANCHORS+[NAMES[opts[np.argmin(v[opts])]]]
    elif method in ('mrs12','stop','size85'):
        bank={k:build(k,x,V) for k in ANCHORS}
        key,predicted=utility(models['size85' if method=='size85' else 'mrs12'],x,Y,bank)
        chosen=ANCHORS+([] if method=='stop' and predicted[0]<=0 else [key])
    else:
        raise KeyError(method)
    p1=perf_counter()
    for name in chosen:
        if name not in bank:
            bank[name]=build(name,x,V)
    p2=perf_counter()
    # With two kernels the legacy 2,3,len list would include the same sum twice.
    if len(bank)==2:
        from shortlist import views,solve,fit_weights,predict
        pool=[]
        for k,g in bank.items():
            pool+=views(k,g,Y)
        pool+=views('+'.join(bank),average(list(bank.values())),Y)
        a,b=bank.values()
        pool.append(solve('*'.join(bank),a.multiply(b).center(),Y))
        w,_,gap=fit_weights(pool,(.1,))['mix0.1']
        scores=predict(pool,w)
    else:
        scores,pool,w,gap=ensemble(bank,Y)
    pred=scores.argmax(1).astype('int16')
    end=perf_counter()
    assert np.isfinite(scores).all() and len(pred)==len(V)
    return pred,dict(selected='|'.join(chosen),families=len(bank),pilot_n=extra,
                     candidates=len(pool),fit=len(x),leading=pool[np.argmax(w)].formula,
                     gain_hat=predicted[0],rank_hat=predicted[1],log_cost_hat=predicted[3],
                     sampling_s=p0-t,anchor_and_rank_s=p1-p0,finish_bank_s=p2-p1,
                     solve_s=end-p2,seconds=end-t)
