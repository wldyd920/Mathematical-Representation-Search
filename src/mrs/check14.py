"""Replay stage 14 choices and vary the search signal and fit signal independently."""
from generate import (anchor,joined,candidate,fit_filter,objective,Filter,GENERATED,SIMPLE,
                      MODES,PRIMARY,SEEDS,BASE_KEY,representative,build,average,path)
from tasks import RES,CACHE,pd,np,DEVELOPMENT,save,internal,origin,digest,FIXED
from effects import ridge,ALPHA
from expressions import text
from stats_mrs import contrast
import json

CHECK=CACHE/'14-replay-v3'
CHECK.mkdir(exist_ok=True)


def evaluate(g,Y,y):
    p,_=ridge(g.k,g.l,Y)
    b=Y.mean(0)
    q=g.l@np.linalg.solve(g.k+ALPHA*len(Y)*np.eye(len(Y)),Y-b)+b
    err=float(abs(p-q).max())
    np.testing.assert_allclose(p,q,atol=2.e-8)
    return int((p.argmax(1)==y).sum()),digest(p.argmax(1)),err


def replay(d,s,m,r):
    dest=CHECK/f'{d}-{s}.json'
    if dest.exists():
        return json.loads(dest.read_text())
    x,Y,v,y,meta=internal(d,s)
    base,e=anchor(x,Y,v)
    assert len(r) in [0,56] and len(m)==8
    assert evaluate(base,Y,y)[0]==m.loc['anchor','correct']
    largest=0.
    max_delta=0.
    preds={}
    for model,f in m.iterrows():
        if model=='anchor':
            continue
        key='simple' if model=='simple8' else 'generated'
        k={'first':1,'generated24':24}.get(model,8)
        options=r[(r.source==key)&(r['mode']==f['mode'])&(r['index']<k)&(r.collapsed==0)]
        # Raw unrounded double precision for ties in squared error.
        pick=options.sort_values(['correct','squared','index'],ascending=[False,True,True])
        j=0 if pick.empty else pick['index'].iloc[0]
        assert f['index']==j
        expr=Filter.load(json.loads(f.recipe))
        assert text(expr.tree)==f.formula==text((SIMPLE if key=='simple' else GENERATED)[j])
        a=expr.transform(x)
        t=expr.transform(v)
        # The first, midpoint and last validation items must stand alone.
        ix=sorted(set([0,len(v)//2,len(v)-1]))
        single=np.vstack([expr.transform(v[i:i+1]) for i in ix])
        max_delta=max(max_delta,float(np.max(abs(t[ix]-single))))
        np.testing.assert_allclose(t[ix],single,atol=1.e-9,rtol=1.e-9)
        n,h,err=evaluate(joined(base,candidate(a,t)),Y,y)
        assert n==f.correct and h==f.pred_hash,(d,s,model)
        largest=max(largest,err)
        if key=='generated':
            preds[(j,f['mode'])]=(n,h)
    cross=[]
    for sel in MODES:
        key=PRIMARY if sel=='residual' else sel
        idx=int(m.loc[key,'index'])
        tree=GENERATED[idx]
        for fit in MODES:
            if (idx,fit) not in preds:
                op=fit_filter(x,tree,idx,objective(Y,e,fit))
                n,h,err=evaluate(joined(base,candidate(op.transform(x),op.transform(v))),Y,y)
                preds[(idx,fit)]=(n,h)
                largest=max(largest,err)
            n,h=preds[(idx,fit)]
            cross.append(dict(dataset=d,group=origin(d),seed=s,select=sel,fit=fit,index=idx,
                              n=len(y),correct=n,acc=100*n/len(y),pred_hash=h))
    row=dict(dataset=d,seed=s,counts=8,hashed=7,one_at_a_time=7*len(ix),
             solve_max_abs=largest,batch_max_abs=max_delta)
    temp=dest.with_suffix('.part')
    temp.write_text(json.dumps([row,cross]))
    temp.replace(dest)
    return row,cross


def main():
    from generate import FOLDER
    table=pd.read_csv(RES/'14/metrics.csv')
    recorded=pd.read_csv(RES/'14/screening.csv')
    check=[]; results=[]
    for j,d in enumerate(DEVELOPMENT):
        for s in SEEDS:
            m=table[(table.dataset==d)&(table.seed==s)].set_index('model')
            z=json.loads((FOLDER/f'{d}-{s}.json').read_text())
            r=pd.DataFrame(z['screening'],columns=recorded.columns)
            other=recorded[(recorded.dataset==d)&(recorded.seed==s)]
            assert np.array_equal(r.gram.values,other.gram.values)
            row,cross=replay(d,s,m,r)
            check.append(row)
            results+=cross
        if (j+1)%10==0:
            print('verified',j+1,flush=True)
    z=save(check,'14/audit')
    q=save(results,'14/crossed')
    assert len(q)==4800 and z.hashed.sum()==2100
    w=q.pivot_table(index=['dataset','group'],columns=['select','fit'],values='acc')
    print(q.groupby(['group','select','fit']).acc.mean().groupby(['select','fit']).mean().unstack().round(3))
    w.columns=['_'.join(t) for t in w.columns]
    w=w.reset_index()
    cs=[]
    for key in w.columns[2:]:
        if key!='residual_residual':
            row=contrast(w,'residual_residual',key)
            delta=(w.residual_residual-w[key]).groupby(w.group).mean()
            leave=(delta.sum()-delta)/(len(delta)-1)
            row.update(min_drop=leave.min(),max_drop=leave.max(),influential=delta.abs().idxmax())
            cs.append(row)
    print(save(cs,'14/crossed_contrasts')[['right','group_mean','low','high']].round(4).to_string(index=False))
    print(z[['solve_max_abs','batch_max_abs']].max())


if __name__=='__main__':
    main()
