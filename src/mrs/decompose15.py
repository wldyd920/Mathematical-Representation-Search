"""Stage 15.2. Cross the head setting with the front-end, vary pooling, inspect routing."""
from design15 import (DIR,filepath,DEVELOPMENT,SEEDS,RES,np,pd,digest,
                       save,origin,internal,decode,evaluate,as_tuple,plans,formula,
                       contrast,json,path,BASE_KEY,BASE,TWO,Signals,FAMILIES)
from circuits import Features,mix,ALPHA,Kernel
from stacking import errors,simplex,adaptive_graph
from generate import anchor
import time

CACHE15=DIR/'effects'
CACHE15.mkdir(exist_ok=True)


def test_case(d,s):
    dest=CACHE15/f'{d}-{s}.json'
    if dest.exists():
        return json.loads(dest.read_text())
    x,Y,v,y,meta=internal(d,s)
    a,_=anchor(x,Y,v)
    old=Kernel(a.k,a.l)
    with np.load(filepath(d,s),allow_pickle=False) as f:
        bank=decode(f,'out_')
        assert np.array_equal(f['truth'],y)
        first={t['model']:t for t in json.loads(str(f['rows']))}
    rows=[]
    def register(tag,p,dim=None,w=None):
        assert np.isfinite(p).all()
        n=int((p.argmax(1)==y).sum())
        if tag in first:
            assert n==first[tag]['correct']
        row=dict(dataset=d,group=origin(d),seed=s,policy=tag,n=len(y),correct=n,acc=100*n/len(y),
                 width=dim,hash=digest(p.argmax(1)),mse=float(((p-np.eye(Y.shape[1])[y])**2).sum(1).mean()))
        if w is not None:
            row.update({'w_'+k:float(a) for k,a in zip(FAMILIES,w)})
        rows.append(row)
    for t,g in [('stage12',old),('fixed',evaluate(BASE,bank)),('R',bank['R']),('RH',evaluate(TWO,bank))]:
        if t=='stage12':
            register(t,g.predict(Y,.01*len(x)))
            register('old_015',g.predict(Y))
        else:
            register(t,g.predict(Y))
            register(t+'_old_alpha',g.predict(Y,.01*len(x)))
    feat=Signals().fit(x)
    def branches():
        u,vp=feat.transform(x,['R'])['R'],feat.transform(v,['R'])['R']
        sizes=[z[0][3].size*4 for z in feat.filters]
        count=min(sizes)
        assert u.shape[1]==sum(sizes) and count%4==0
        base=np.arange(u.shape[1])
        # Same number of columns for single-view and combined variants.
        left=base[:count]
        right=base[sizes[0]:sizes[0]+count]
        half=np.arange(count//4)%2==0
        m=half.repeat(4)
        subsets={'raw':left,'diff':right,'both_half':np.r_[left[m],right[~m]],
                 'positive':base[::4],'run':base[1::4],'excess':base[2::4],'position':base[3::4],
                 'four_pool':base[::4]+(np.arange(len(base)//4)%4)}
        # Each location has four summaries. Rotate the chosen statistic across locations.
        for tag,idx in subsets.items():
            h=Features.fit(u[:,idx]).gram(vp[:,idx])
            register(tag,h.predict(Y),len(idx))
        full=Features.fit(u).gram(vp)
        np.testing.assert_allclose(full.k,bank['R'].k,atol=1.e-8)
        for z in feat.filters:
            z[0][3][:]=0
        h=Features.fit(feat.transform(x,['R'])['R']).gram(feat.transform(v,['R'])['R'])
        register('zero',h.predict(Y),u.shape[1])
    branches()
    tick=time.perf_counter()
    C,E,acc=errors(bank,Y)
    w=simplex(C)
    adaptive_time=time.perf_counter()-tick
    p=np.stack([b.predict(Y) for b in bank.values()])
    wt=acc**4
    wt=wt/wt.sum() if wt.sum()>0 else np.ones(4)/4
    for method,coef in [('stack',w),('weak',simplex(C,.01)),('strong',simplex(C,.25)),('vote',wt),
                        ('best_one',np.eye(4)[np.argmin(np.diag(C))])]:
        register(method+'_early',mix(list(bank.values()),coef).predict(Y),w=coef)
        register(method+'_late',np.tensordot(coef,p,axes=1),w=coef)
    tree=adaptive_graph(bank,Y)
    register('loo_graph',evaluate(tree,bank).predict(Y))
    for rule in ['designed','weights']:
        t=as_tuple(json.loads(first[rule]['program']))
        register(rule,evaluate(t,bank).predict(Y))
    extra=dict(dataset=d,group=origin(d),seed=s,n=len(y),selection_seconds=adaptive_time,
               positive=int((w>1.e-7).sum()),graph=formula(tree))
    tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps([rows,extra],allow_nan=False))
    tmp.replace(dest)
    return rows,extra


def collect():
    allrows=[]; info=[]
    for i,d in enumerate(DEVELOPMENT):
        for s in SEEDS:
            r,h=test_case(d,s)
            allrows+=r
            info.append(h)
        if (i+1)%10==0:
            print('tested',i+1,flush=True)
    z=save(allrows,'15/ablation')
    t=save(info,'15/routes')
    np.testing.assert_allclose(z.acc,100*z.correct/z.n)
    w=z.pivot_table(index=['dataset','group'],columns='policy',values='acc').reset_index()
    g=w.groupby('group').mean(numeric_only=True)
    m=g.mean().sort_values(ascending=False)
    print(m.round(3).to_string())
    rows=[]
    for a,b in [('fixed','stage12'),('fixed','old_015'),('fixed_old_alpha','stage12'),('old_015','stage12'),
                ('fixed','fixed_old_alpha'),('R','R_old_alpha'),('R','zero'),('R','positive'),('R','four_pool'),
                ('four_pool','positive'),('both_half','raw'),('both_half','diff'),('stack_early','stack_late'),
                ('stack_early','vote_early'),('stack_early','weights'),('stack_early','best_one_early'),
                ('stack_early','weak_early'),('stack_early','strong_early'),('loo_graph','designed')]+[
                (k,r) for k in ['weights','stack_early','stack_late','loo_graph','vote_early','best_one_early']
                for r in ['R','RH','fixed']]:
        c=contrast(w,a,b)
        c['mean_left']=m[a]
        c['mean_right']=m[b]
        dr=g[a]-g[b]
        drop=(dr.sum()-dr)/(len(dr)-1)
        c.update(min_drop=drop.min(),max_drop=drop.max())
        rows.append(c)
    print(save(rows,'15/ablation_contrasts')[['left','right','group_mean','low','high']].round(3).to_string(index=False))
    print('active',t.positive.value_counts().sort_index().to_dict(),'time',t.selection_seconds.median())
    print(z.query("policy=='stack_early'").groupby('group')[['w_'+k for k in FAMILIES]].mean().mean())


if __name__=='__main__':
    collect()
