"""Independent prediction replay, oracle diagnostic and transfer of stored stage 14 expressions."""
from design15 import (DIR,BASE,TWO,FAMILIES,filepath,DEVELOPMENT,SEEDS,RES,np,pd,digest,
                       save,origin,internal,decode,evaluate,as_tuple,plans,formula,objective,
                       solve_count,nested,contrast,json,path,BASE_KEY)
from circuits import Features,mix,ALPHA
from expressions import Filter
from stats_mrs import interval


def verify(d,s,metrics,trials,expr):
    dest=DIR/f'replay-{d}-{s}.json'
    if dest.exists():
        return json.loads(dest.read_text())
    x,Y,v,t,meta=internal(d,s)
    f=np.load(filepath(d,s),allow_pickle=False)
    bank=decode(f,'out_')
    assert np.array_equal(Y,f['Y']) and np.array_equal(t,f['truth'])
    with np.load(path(d,s),allow_pickle=False) as z:
        assert z['correct'][BASE_KEY]==metrics.loc['stage12','correct']
    ix,j=f['i'],f['j']
    ij=nested(x,Y)
    assert (ij is None)==(len(j)==0)
    if ij is not None:
        assert np.array_equal(ix,ij[0]) and np.array_equal(j,ij[1])
    maxgap=0.
    for name,row in metrics.iterrows():
        if name=='stage12':
            continue
        tree=as_tuple(json.loads(row.program))
        if name=='late':
            pred=sum(bank[k].predict(Y) for k in FAMILIES)/4
        else:
            K=evaluate(tree,bank)
            pred=K.predict(Y)
            q=K.l@np.linalg.solve(K.k+ALPHA*np.eye(len(x)),Y-Y.mean(0))+Y.mean(0)
            maxgap=max(maxgap,float(np.max(abs(pred-q))))
            np.testing.assert_allclose(pred,q,atol=1.e-8)
        y=pred.argmax(1).astype(np.int16)
        assert digest(y)==row.pred_hash and np.array_equal(y,f['pred_'+name]),(d,s,name)
        assert int((y==t).sum())==row.correct
    scored=[]
    if len(j):
        inside=decode(f,'in_')
        order,ops=plans(inside,Y[ix])
        for tag,trees in ops.items():
            w=trials[trials['mode']==tag].sort_values('index')
            assert len(w)==len(trees)==9
            for a,row in zip(trees,w.itertuples(index=False)):
                assert row.syntax==formula(a) and row.solves==solve_count(a)
                h=evaluate(a,inside).predict(Y[ix])
                assert abs(objective(h,Y[j])-row.error)<1.e-9
                p=evaluate(a,bank).predict(Y)
                correct=int((p.argmax(1)==t).sum())
                scored.append(dict(dataset=d,seed=s,group=origin(d),mode=tag,index=row.index,
                   picked=int(row.index==w.loc[w.error.idxmin(),'index']),
                   n=len(t),correct=correct,acc=100*correct/len(t),inner_loss=row.error))
            assert metrics.loc[tag,'syntax']==w.loc[w.error.idxmin(),'syntax']
            if tag=='designed':
                limit=w[w.total_solves<=9]
                assert metrics.loc['budget','syntax']==limit.loc[limit.error.idxmin(),'syntax']
    else:
        assert len(trials)==0
        assert all(metrics.loc[tag,'syntax']==formula(BASE) for tag in ['weights','designed','random','budget'])
    f.close()
    output=dict(dataset=d,group=origin(d),seed=s,checks=16,independent_max=maxgap,
        n=len(t),fit=len(x),classes=Y.shape[1],channels=x.shape[1],candidates=len(scored))
    for label in ['generated8','simple8']:
        fil=Filter.load(json.loads(expr.loc[label,'recipe']))
        extra=Features.fit(fil.transform(x)).gram(fil.transform(v))
        p=mix([*bank.values(),extra]).predict(Y)
        output[label]=100*int((p.argmax(1)==t).sum())/len(t)
        output[label+'_hash']=digest(p.argmax(1))
    tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps([output,scored]))
    tmp.replace(dest)
    return output,scored


def main():
    metrics=pd.read_csv(RES/'15/metrics.csv')
    trials=pd.read_csv(RES/'15/trials.csv',float_precision='round_trip')
    eq=pd.read_csv(RES/'14/metrics.csv')
    def sub(df,d,s):
        return df[(df.dataset==d)&(df.seed==s)]
    results=[]; rows=[]
    for k,d in enumerate(DEVELOPMENT):
        for s in SEEDS:
            a,b=verify(d,s,sub(metrics,d,s).set_index('model'),sub(trials,d,s),sub(eq,d,s).set_index('model'))
            results.append(a)
            rows+=b
        if (k+1)%25==0:
            print('verified',k+1,flush=True)
    q=save(results,'15/replay')
    z=save(rows,'15/ceiling_inputs')
    assert len(z)==len(trials) and q.checks.sum()==4800
    index=['dataset','group','seed']
    w=metrics.pivot(index=index,columns='model',values='acc').reset_index().merge(q,on=index,validate='1:1')
    for mode in ['designed','random','weights']:
        g=z[z['mode']==mode]
        best=g.groupby(index).acc.max().rename(mode+'_best')
        mean=g.groupby(index).acc.mean().rename(mode+'_mean')
        chosen=g[g.picked==1].set_index(index).acc.rename(mode+'_check')
        for f in [best,mean,chosen]:
            w=w.merge(f.reset_index(),on=index,how='left',validate='1:1')
            w[f.name]=w[f.name].fillna(w.fixed)
        np.testing.assert_allclose(w[mode+'_check'],w[mode])
    save(w,'15/diagnostics')
    checks=[]
    for a,b in [(m,'fixed') for m in ['simple8','generated8','designed_best','weights_best','random_best']]+[
                ('generated8','simple8'),('designed','designed_mean'),('designed','weights'),('fixed','stage12')]:
        checks.append(contrast(w,a,b))
    print(save(checks,'15/additional')[['left','right','group_mean','low','high']].round(3).to_string(index=False))
    out=[]
    for name,mask in [('small',w.fit<=40),('binary',w.classes==2),('multivariate',w.channels>1)]:
        for val in [True,False]:
            for a,b in [('designed','fixed'),('fixed','stage12'),('designed','weights'),('generated8','fixed')]:
                out.append(dict(rule=name,present=val,**contrast(w.loc[mask==val],a,b)))
    save(out,'15/sensitivity')
    print('max solver abs difference',q.independent_max.max())
    print('median sweep seconds',trials.groupby(['dataset','seed','mode']).elapsed.sum().groupby('mode').median())
    print('mode by order',z[z.picked==1].groupby(['mode','index']).size().unstack(fill_value=0))


if __name__=='__main__':
    main()
