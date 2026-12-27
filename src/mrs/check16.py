"""Restore all rules from the published table, audit choices and verify prediction hashes."""
from learn16 import (data,DEVELOPMENT,SEEDS,SHAPES,MODELS,get_kernel,RES,np,pd,save,json,
                     Basis,train,digest,criterion)
from rules16 import Rule
from stats_mrs import contrast


def main():
    catalog=pd.read_csv(RES/'16/programs.csv')
    rules={r.id:Rule.restore(json.loads(r.definition)) for r in catalog.itertuples()}
    y=pd.read_csv(RES/'16/selection.csv',float_precision='round_trip')
    x=pd.read_csv(RES/'16/metrics.csv')
    keys=['dataset','seed','shape']
    candidates=y.set_index(keys).sort_index()
    choices=x.set_index(keys).sort_index()
    out=[]
    for idx,d in enumerate(DEVELOPMENT):
        for s in SEEDS:
            Y,t,i,j,inner,outer,anchors=data(d,s)
            for sh in SHAPES:
                K=get_kernel(outer,sh)
                space=Basis(K,Y)
                key=(d,s,sh)
                rows=choices.loc[key]
                assert sorted(rows.method)==sorted(MODELS)
                if len(j):
                    a=candidates.loc[key]
                    assert len(a)==56
                    b=get_kernel(inner,sh)
                    small=Basis(b,Y[i])
                for row in rows.itertuples():
                    r=rules[row.program]
                    check_loss=None
                    if row.method not in ['first','base'] and len(j):
                        test=a[a.method==row.method].sort_values(['criterion','index']).iloc[0]
                        assert test['index']==row.index and test.ok
                        p=train(r,small,b,Y[i])
                        check_loss=abs(criterion(p,Y[j])-test.criterion)
                        assert check_loss<1.e-10
                    else:
                        assert row.index==(-1 if row.method!='first' or not len(j) else 0)
                    p=train(r,space,K,Y)
                    pred=p.argmax(1).astype(np.int16)
                    assert len(t)==row.n and int((pred==t).sum())==row.correct and digest(pred)==row.hash
                    if r.update.kind=='closed':
                        np.testing.assert_allclose(p,space.run(r),atol=1.e-7)
                    if row.method=='base':
                        assert np.array_equal(pred,anchors[sh])
                    out.append(dict(dataset=d,group=row.group,seed=s,shape=sh,method=row.method,
                              n=len(t),correct=int((t==pred).sum()),selection_error=check_loss,
                              rule=row.program,exact_match=int(np.array_equal(anchors[sh],pred)),
                              changed=int((anchors[sh]!=pred).sum())))
        if (idx+1)%30==0:
            print('replayed',idx+1,flush=True)
    z=save(out,'16/replay')
    assert len(z)==5400
    print('replayed',len(z),'selection max discrepancy',z.selection_error.max())
    rates=z.groupby(['shape','method']).agg(same=('exact_match','sum'),changed=('changed','sum'),total=('n','sum'))
    print(save(rates.reset_index(),'16/stability').to_string(index=False))
    cells=x.pivot(index=['dataset','group','seed','shape'],columns='method',values='acc').reset_index()
    cells['interaction']=cells.joint-cells.loss-cells['update']+cells.base
    cells['zero']=0.
    cs=[]
    for sh in SHAPES:
        f=cells[cells['shape']==sh]
        cs.append(dict(shape=sh,**contrast(f,'interaction','zero')))
    print(save(cs,'16/interaction')[['shape','group_mean','low','high']].round(3))


if __name__=='__main__':
    main()
