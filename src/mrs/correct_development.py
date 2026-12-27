"""Recompute grouped 11I hit rates, 11J shortlist accuracy and 11L routing after the layout fix."""
from tasks import np,pd,RES,inputs,save,labels,NAMES,sample
from learn import forest,design,archive
from develop import old_eval,build,ensemble,views,metric
from sklearn.model_selection import GroupKFold
from correction import test_layout


def cv():
    z = pd.read_csv(RES/'12/aligned_history.csv')
    orig = pd.read_csv(inputs.OUT/'cv.csv')
    rows=[]
    for fold,(tr,te) in enumerate(GroupKFold(8).split(z,groups=z.group)):
        h,b = z.iloc[tr],z.iloc[te].copy()
        b['pred'] = forest().fit(design(h),h.quality).predict(design(b))
        for d,u in b.groupby('dataset'):
            rank = u.sort_values('pred',ascending=False,kind='stable')
            for k in range(1,7):
                prev = orig[(orig.dataset==d)&(orig.k==k)&(orig.rule=='prediction')].iloc[0]
                assert prev.fold==fold
                rows.append(dict(dataset=d,k=k,fold=fold,old_hit=prev.top,
                                 corrected_hit=int(rank.risk.min()==rank.risk.iloc[:k].min()),
                                 old=prev.selected,corrected='|'.join(rank.op.iloc[:k])))
    return save(rows,'12/layout_cv')


def main():
    test_layout()
    check=cv()
    ref = pd.read_csv(inputs.OUT/'development.csv').set_index('dataset')
    rows=[]
    for d,load in archive():
        x,y=load()
        if x.ndim==2:
            x=x[:,None]
        v,t=old_eval(d)
        target=np.searchsorted(np.unique(y),t)
        Y=labels(y)
        tr=sample(Y,144)
        ix=np.random.default_rng(1110).permutation(len(t))[:64]
        x,Y,v,t=x[tr],Y[tr],v[ix],target[ix]
        picked=check[(check.dataset==d)&(check.k.isin([3,4,6]))]
        keys=dict.fromkeys(k for item in list(picked.old)+list(picked.corrected) for k in item.split('|'))
        bank={k:build(k,x,v) for k in keys}
        basic={k:views(k,g,Y) for k,g in bank.items()}
        for r in picked.itertuples():
            row=dict(dataset=d,k=r.k,fixed=ref.loc[d,'fixed'+str(r.k)])
            for label in ('old','corrected'):
                part={k:bank[k] for k in getattr(r,label).split('|')}
                row[label]=metric(ensemble(part,Y,basic)[0],t)
            np.testing.assert_allclose(ref.loc[d,'prediction'+str(r.k)],row['old'],atol=1.e-6)
            rows.append(row)
        print(len(rows)//3,d,flush=True)
    print(save(rows,'12/layout_development').groupby('k')[['fixed','old','corrected']].mean())
    print(check.groupby('k')[['old_hit','corrected_hit']].sum())
    l=pd.read_csv(inputs.OUT/'l_comparison.csv').set_index('dataset')
    u=pd.read_csv(RES/'12/layout_check.csv')
    z=u[u.series=='11L'].set_index('dataset')
    z['route']=l.path
    z['routed_old']=z.old.where(z.route!='fixed',z.fixed)
    z['routed_corrected']=z.aligned.where(z.route!='fixed',z.fixed)
    np.testing.assert_allclose(l.loc[z.index,'conditional'],z.routed_old,atol=1.e-6)
    save(z.reset_index(),'12/layout_routed')
    print(z[['routed_old','routed_corrected']].mean())


if __name__=='__main__':
    main()
