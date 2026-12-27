"""Stage 14. Generate time-series equations using only nested training labels."""
from tasks import np,pd,RES,CACHE,DEVELOPMENT,save,origin,NAMES,internal,FIXED,digest,time,split
from effects import GROUPS,SEEDS,build,average,representative,ridge,path
from expressions import (compose,stems,project,lag_from,Graph,delayed,step_scale,
                         objective,covariance,solve_filters,pool,fit_filter,Filter,text,checks)
from operators import Gram,gram
from stats_mrs import contrast,interval
from pathlib import Path
import json

FOLDER=CACHE/'expression-results-v1'
FOLDER.mkdir(exist_ok=True)
PRIMARY='generated8'
MODES=['residual','labels','shuffle','random']
BASE_KEY=GROUPS.index(tuple(sorted(NAMES.index(k) for k in FIXED)))
GENERATED,ATTEMPTS=compose()
SIMPLE=stems()
SEED=1414


def anchor(x,Y,v):
    base=average([representative(build(k,x,v)) for k in FIXED])
    _,err=ridge(base.k,base.l[:1],Y,press=True)
    return base,err


def joined(g,h):
    return Gram(.75*g.k+.25*h.k,.75*g.l+.25*h.l,.75*g.diag+.25*h.diag)


def candidate(z,v):
    return representative(gram(z,v).scale())


def nested(x,Y):
    # Inputs have already been de-duplicated. Preserve singletons for fitting.
    if len(Y)==Y.shape[1]:
        return None
    tr,te=split(x,Y.argmax(1),SEED,max(48,Y.shape[1]),48)
    assert not set(tr)&set(te)
    return tr,te


def options(x,Y,v,target,source,name,modes,limit=None):
    base,err=source
    r={m:objective(Y,err,m) for m in modes}
    a=project(x)
    b=project(v)
    lag=lag_from(a)
    T=Graph(a,lag)
    V=Graph(b,lag)
    bank=GENERATED if name=='generated' else SIMPLE
    records=[]
    for j,tree in enumerate(bank[:limit]):
        start=time.perf_counter()
        step=step_scale(j,lag,a.shape[2])
        z=delayed(T.run(tree),step)
        val=delayed(V.run(tree),step)
        c=covariance(z)
        construction=time.perf_counter()-start
        for mode in modes:
            if j>=8 and mode!='residual':
                continue
            tic=time.perf_counter()
            w=solve_filters(c,r[mode],SEED+j)
            K=candidate(pool(z,w),pool(val,w))
            q=joined(base,K)
            pred,_=ridge(q.k,q.l,Y)
            mse=np.mean(np.sum((pred-target)**2,axis=1))
            acc=(pred.argmax(1)==target.argmax(1)).mean()
            assert np.isfinite(mse)
            records.append(dict(source=name,mode=mode,index=j,lag=lag,step=step,correct=int(round(acc*len(v))),
                 n=len(v),squared=mse,gram=digest(K.k.round(8)),collapsed=int(np.trace(K.k)<1.e-9),
                 shared_s=construction,eval_s=time.perf_counter()-tic))
    return records


def select(records,mode,name,k):
    z=[r for r in records if r['source']==name and r['mode']==mode and r['index']<k and not r['collapsed']]
    if not z:
        return 0
    return min(z,key=lambda b:(-b['correct'],b['squared'],b['index']))['index']


def screen(x,Y):
    result=nested(x,Y)
    if result is None:
        return [],0,0
    i,j=result
    source=anchor(x[i],Y[i],x[j])
    trials=options(x[i],Y[i],x[j],Y[j],source,'generated',MODES)
    trials+=options(x[i],Y[i],x[j],Y[j],source,'simple',['residual'])
    return trials,len(i),len(j)


def subset_search(x,Y,k=8,mode='residual'):
    """Deployment path: construct only the requested options."""
    ij=nested(x,Y)
    if ij is None:
        return 0
    i,j=ij
    b=anchor(x[i],Y[i],x[j])
    q=options(x[i],Y[i],x[j],Y[j],b,'generated',[mode],limit=k)
    return select(q,mode,'generated',k)


def run_one(d,seed):
    dest=FOLDER/f'{d}-{seed}.json'
    if dest.exists():
        return
    x,Y,v,truth,meta=internal(d,seed)
    start=time.perf_counter()
    trials,nf,nv=screen(x,Y)
    t=time.perf_counter()
    A,err=anchor(x,Y,v)
    control,_=ridge(A.k,A.l,Y)
    correct=(control.argmax(1)==truth).sum()
    with np.load(path(d,seed),allow_pickle=False) as z:
        assert digest(x)==z['xhash'] and digest(truth)==z['yhash']
        assert correct==z['correct'][BASE_KEY],(d,seed,correct,int(z['correct'][BASE_KEY]))
    base=dict(dataset=d,group=origin(d),seed=seed,n=len(truth),screen_n=nf,screen_valid=nv,
              screen_all_s=t-start,anchor_s=time.perf_counter()-t)
    measures=[dict(**base,model='anchor',correct=int(correct),acc=100*correct/len(truth),
                   formula='',mode='none',index=-1,joint_s=0)]
    settings=[('simple8','simple','residual',8),('first','generated','residual',1),
              (PRIMARY,'generated','residual',8),('generated24','generated','residual',24)]
    settings += [(k,'generated',k,8) for k in MODES[1:]]
    for label,src,mode,count in settings:
        b=select(trials,mode,src,count)
        tree=(SIMPLE if src=='simple' else GENERATED)[b]
        tick=time.perf_counter()
        op=fit_filter(x,tree,b,objective(Y,err,mode))
        u,w=op.transform(x),op.transform(v)
        H=candidate(u,w)
        g=joined(A,H)
        scores,_=ridge(g.k,g.l,Y)
        elapsed=time.perf_counter()-tick
        n=(scores.argmax(1)==truth).sum()
        assert np.isfinite(scores).all()
        recipe=json.dumps(op.export(),separators=(',',':'))
        np.testing.assert_allclose(Filter.load(json.loads(recipe)).transform(v[:1]),w[:1],atol=1.e-8)
        measures.append(dict(**base,model=label,correct=int(n),acc=100*n/len(truth),formula=text(tree),
                mode=mode,index=int(b),joint_s=elapsed,recipe=recipe,dimensions=u.shape[1],
                collapsed=int(np.trace(H.k)<1.e-9),pred_hash=digest(scores.argmax(1))))
    tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps(dict(metrics=measures,screening=[dict(dataset=d,seed=seed,**r) for r in trials]),
                              allow_nan=False))
    tmp.replace(dest)


def collect():
    m=[]; s=[]
    for d in DEVELOPMENT:
        for seed in SEEDS:
            raw=json.loads((FOLDER/f'{d}-{seed}.json').read_text())
            m+=raw['metrics']
            s+=raw['screening']
    for row in m:
        row['group']=origin(row['dataset'])
    df=save(m,'14/metrics')
    t=save(s,'14/screening')
    save([dict(source=src,index=j,formula=text(a),tree=json.dumps(a,separators=(',',':')))
          for src,bank in [('generated',GENERATED),('simple',SIMPLE)] for j,a in enumerate(bank)],'14/equations')
    assert len(df)==150*2*8
    np.testing.assert_allclose(df.acc,100*df.correct/df.n)
    wide=df.pivot_table(index=['dataset','group'],columns='model',values='acc').reset_index()
    rows=[contrast(wide,PRIMARY,k) for k in ['anchor','simple8','labels','shuffle','random','first','generated24']]
    rows+=[contrast(wide,'generated24','anchor'),contrast(wide,'simple8','anchor')]
    print(save(rows,'14/contrasts')[['left','right','group_mean','low','high']].round(3).to_string(index=False))
    print(save(df.groupby(['model','group']).acc.mean().groupby('model').mean().reset_index(),'14/means').to_string(index=False))
    count=t.groupby(['dataset','seed','source','mode']).gram.agg(['size','nunique'])
    count['duplicates']=count['size']-count['nunique']
    save(count.reset_index(),'14/duplicates')
    print('assessed',len(t),'pilot kernels, duplicate within-arm',count.duplicates.sum(),'collapsed',t.collapsed.sum())
    print('no inner split',(df[df.model=='anchor'].screen_valid==0).sum(),'attempted',ATTEMPTS)


if __name__=='__main__':
    checks()
    for j,d in enumerate(DEVELOPMENT):
        start=time.perf_counter()
        for s in SEEDS:
            run_one(d,s)
        print(j+1,d,round(time.perf_counter()-start,2),flush=True)
    collect()
