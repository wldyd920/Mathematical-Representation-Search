"""Stage 15: selective search over input-matched kernel circuits, with two outer TRAIN splits."""
from tasks import (np,pd,RES,CACHE,save,origin,DEVELOPMENT,digest,split,internal,time,FIXED,NAMES)
from effects import SEEDS,GROUPS,path
from signals import Budget,Signals,FAMILIES
from circuits import (BASE,TWO,Kernel,banks,plans,evaluate,objective,formula,screen,as_tuple)
from stats_mrs import contrast,holm
import json
import sys

TAG='arch-v1'
DIR=CACHE/TAG
DIR.mkdir(exist_ok=True)
BASE_KEY=GROUPS.index(tuple(sorted(NAMES.index(k) for k in FIXED)))
PRIMARY='designed'


def timing():
    return time.perf_counter()


def build(x,v,budget=Budget()):
    start=timing()
    state=Signals(budget).fit(x)
    a=state.transform(x)
    middle=timing()
    b=state.transform(v)
    ready=timing()
    g=banks(a,b)
    log=dict(train_s=middle-start,valid_s=ready-middle,gram_s=timing()-ready)
    for k in FAMILIES:
        log['width_'+k]=a[k].shape[1]
        assert np.isfinite(g[k].k).all() and np.isfinite(g[k].l).all()
    return g,log


def nested(x,Y):
    if len(Y)==Y.shape[1]:
        return None
    # split() removes identical signals, keeping training coverage for each class.
    return split(x,Y.argmax(1),1501,max(144,Y.shape[1]),96)


def solve_count(t):
    return 1+formula(t).count('next(')


def select(inner,Y,T):
    estimates=[]
    orders={}
    if inner is None:
        return {k:BASE for k in ('designed','random','weights','budget','first')},[],{}
    start=timing()
    order,candidates=plans(inner,Y)
    setup=timing()-start
    orders['first']=candidates[PRIMARY][1]
    for name in candidates:
        programs=candidates[name]
        scores=[]
        total=0
        for j,tree in enumerate(programs):
            tic=timing()
            p=evaluate(tree,inner).predict(Y)
            score=objective(p,T)
            elapsed=timing()-tic
            total+=solve_count(tree)
            estimates.append(dict(mode=name,index=j,order=''.join(order),syntax=formula(tree),
                              n_train=len(Y),n_val=len(T),correct=int((p.argmax(1)==T.argmax(1)).sum()),
                              error=score,elapsed=elapsed,solves=solve_count(tree),total_solves=total))
            scores.append((score,j,tree,total))
        orders[name]=min(scores)[2]
        if name==PRIMARY:
            orders['budget']=min(s for s in scores if s[3]<=9)[2]
    return orders,estimates,dict(order_s=setup,order=''.join(order))


def encode(prefix,bank):
    return {prefix+k+part:getattr(h,part) for k,h in bank.items() for part in ['k','l']}


def decode(store,prefix):
    return {k:Kernel(store[prefix+k+'k'],store[prefix+k+'l']) for k in FAMILIES}


def filepath(d,seed):
    return DIR/f'{d}-{seed}.npz'


def run_one(d,seed):
    dest=filepath(d,seed)
    if dest.exists():
        return
    x,Y,v,truth,meta=internal(d,seed)
    with np.load(path(d,seed),allow_pickle=False) as z:
        assert digest(x)==str(z['xhash']) and digest(truth)==str(z['yhash'])
        baseline=int(z['correct'][BASE_KEY])
    ij=nested(x,Y)
    inner=None
    details={}
    if ij is not None:
        i,j=ij
        inner,details=build(x[i],x[j])
        choices,sweep,info=select(inner,Y[i],Y[j])
    else:
        i=j=np.array([],int)
        choices,sweep,info=select(None,None,None)
    # The selected symbolic circuit is frozen. Only refit the input mappings and head.
    outer,outer_cost=build(x,v)
    programs={**{k:k for k in FAMILIES},'RH':TWO,'fixed':BASE,**choices,
              **{'drop_'+k:('mix',*(h for h in FAMILIES if h!=k)) for k in FAMILIES}}
    common=dict(dataset=d,group=origin(d),seed=seed,fit=len(x),n=len(v),classes=Y.shape[1],
                inner_fit=len(i),inner_eval=len(j))
    log=dict(**common,**info,**outer_cost,**{'inner_'+k:t for k,t in details.items()})
    out={}
    records=[]
    for policy,tree in [*programs.items(),('late',('late',*FAMILIES))]:
        tic=timing()
        if policy=='late':
            p=np.mean([outer[k].predict(Y) for k in FAMILIES],axis=0)
        else:
            p=evaluate(tree,outer).predict(Y)
        seconds=timing()-tic
        assert np.isfinite(p).all()
        pred=p.argmax(1)
        out['pred_'+policy]=pred.astype(np.int16)
        n=int((pred==truth).sum())
        records.append(dict(**common,model=policy,program=json.dumps(tree,separators=(',',':')),
                  syntax=formula(tree),correct=n,acc=100*n/len(v),head_s=seconds,
                  mse=float(np.mean(np.sum((p-np.eye(Y.shape[1])[truth])**2,axis=1))),
                  pred_hash=digest(out['pred_'+policy])))
    records.append(dict(**common,model='stage12',correct=baseline,acc=100*baseline/len(v)))
    trial=[dict(dataset=d,group=origin(d),seed=seed,**r) for r in sweep]
    p=dest.with_suffix('.part')
    with p.open('wb') as fp:
        np.savez(fp,Y=Y,truth=truth,i=i,j=j,rows=json.dumps(records),timing=json.dumps(log),trials=json.dumps(trial),
                 **encode('out_',outer),**encode('in_',inner or {}),**out)
    p.replace(dest)


def collect():
    rows=[]; trials=[]; timing_rows=[]
    for d in DEVELOPMENT:
        for seed in SEEDS:
            with np.load(filepath(d,seed),allow_pickle=False) as z:
                rows+=json.loads(str(z['rows']))
                timing_rows.append(json.loads(str(z['timing'])))
                trials+=json.loads(str(z['trials']))
    df=save(rows,'15/metrics')
    s=save(trials,'15/trials',precision='%.17g')
    ts=save(timing_rows,'15/timing')
    s1=s.groupby(['dataset','seed','mode'])[['elapsed','solves']].sum().reset_index()
    save(s1,'15/resources')
    assert len(df)==150*2*17
    assert len(s)==(ts.inner_fit>0).sum()*27
    w=df.pivot_table(index=['dataset','group'],columns='model',values='acc').reset_index()
    main=[contrast(w,'designed',m) for m in ('fixed','weights','random','first','RH','late','stage12')]
    main+=[contrast(w,'budget','weights'),contrast(w,'budget','fixed')]
    main+=[contrast(w,'fixed',m) for m in ['stage12','RH','late','H','R','Q','X']+['drop_'+k for k in FAMILIES]]
    for row in main:
        diff=(w[row['left']]-w[row['right']]).groupby(w.group).mean()
        leave=(diff.sum()-diff)/(len(diff)-1)
        row.update(min_drop=leave.min(),max_drop=leave.max(),influential=diff.abs().idxmax())
    for r,p in zip(main[:2],holm([r['sign_p'] for r in main[:2]])):
        r['holm']=p
        r['pass_primary']=bool(r['group_mean']>=.5 and r['low']>0 and p<.05)
    print(save(main,'15/contrasts')[['left','right','group_mean','low','high','holm']].round(3).to_string(index=False))
    a=w.groupby('group').mean(numeric_only=True).mean()
    summary=pd.DataFrame(dict(model=a.index,group_mean=a.values,task_mean=w[a.index].mean().values))
    print(save(summary,'15/means').round(3).to_string(index=False))
    print('unavailable',sum(ts.inner_fit==0))


if __name__=='__main__':
    for j,d in enumerate(DEVELOPMENT):
        tic=timing()
        for seed in SEEDS:
            run_one(d,seed)
        print(j+1,d,round(timing()-tic,3),flush=True)
    collect()
