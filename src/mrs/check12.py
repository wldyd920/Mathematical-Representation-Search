"""Second derivation from integer counts and a fresh solve in the original space."""
from tasks import np, pd, RES, save, origin, DEVELOPMENT, internal
from effects import GROUPS, NAMES, path, SEEDS, PAIRS, OPTIONS, EX, build, representative, average
from stats_mrs import contrast
from scipy.linalg import solve


def raw_check():
    top=RES/'12'
    f=pd.read_csv(top/'formulas.csv')
    z=pd.read_csv(top/'outcomes.csv')
    assert list(f.formula)==['+'.join(NAMES[i] for i in g) for g in GROUPS]
    assert not z.duplicated(['dataset','seed','key']).any() and len(z)==89400
    assert (z.correct<=z.n).all() and (z.correct>=0).all()
    assert set(z.dataset)==set(DEVELOPMENT)
    pivot=(100*z.correct/z.n).groupby([z.dataset,z.seed,z.key]).mean().unstack('key')
    gains,err,nrows=[],[],0
    for i,d in enumerate(DEVELOPMENT):
        for s in SEEDS:
            scores=pivot.loc[(d,s)].to_numpy()
            with np.load(path(d,s),allow_pickle=False) as a:
                p,y=a['predictions'],a['truth']
                assert np.array_equal((p==y).sum(1),a['correct'])
                np.testing.assert_allclose(100*(p==y).mean(1),scores)
                nrows+=p.size
            g=scores[EX]-scores[12:78,None]
            gains.append(dict(dataset=d,group=origin(d),seed=s,possible=(g.max(-1)>1.e-9).mean(),
                              oracle=g.max(-1).mean(),avg=g.mean(),abs_change=abs(g).mean()))
            if i%17==0:
                x,Y,v,t,m=internal(d,s)
                # Validate representative keys by solving the full intercept block
                # without assuming a perfectly centered Gram.
                names=GROUPS[0]+GROUPS[38]+GROUPS[156]
                bank={j:representative(build(NAMES[j],x,v)) for j in names}
                for k in (0,38,156):
                    a=average([bank[j] for j in GROUPS[k]])
                    K=np.block([[a.k+.01*len(Y)*np.eye(len(Y)),np.ones((len(Y),1))],
                                [np.ones((1,len(Y))),np.zeros((1,1))]])
                    rhs=np.vstack([Y,np.zeros(Y.shape[1])])
                    u=solve(K,rhs,assume_a='sym')
                    q=a.l@u[:-1]+u[-1]
                    row=z[(z.dataset==d)&(z.seed==s)&(z.key==k)].iloc[0]
                    err.append(abs(row.squared_error-((q-np.eye(Y.shape[1])[t])**2).sum(1).mean()))
                    # Small floating-point ties are permitted only if the original
                    # class belongs to the tie in the independent solve.
                    with np.load(path(d,s),allow_pickle=False) as res:
                        old=res['predictions'][k]
                    assert np.max(q.max(1)-q[np.arange(len(q)),old])<=1.e-8
    assert max(err)<1.e-7
    df=pd.DataFrame(gains)
    par=pd.read_csv(top/'prediction_error.csv').set_index('dataset')
    for a,b in [('oracle','oracle_gain'),('avg','all_change'),('abs_change','zero_mae'),('possible','possible')]:
        np.testing.assert_allclose(df.groupby('dataset')[a].mean(),par.sort_index()[b],atol=1.e-7)
    z=pd.read_csv(top/'curves.csv')
    z['order']=z['order'].str.replace(r'\d+$','',regex=True)
    z['trial']=z.order+'_'+z.budget
    wide=z.pivot_table(index=['dataset','group'],columns='trial',values='regret').reset_index()
    t=save([contrast(wide,a,b) for a,b in [('random_10','random_85'),('far_60','near_60'),
        ('random_60','near_60'),('near_all_train','near_60'),('diverse_85','near_85')]],'12/curve_checks')
    print(t[['left','right','group_mean','low','high']].round(3).to_string(index=False))
    print(save([dict(outcomes=len(pivot)*298,deltas=len(pivot)*660,checked_predictions=nrows,
        independent_solves=len(err),max_abs_error=max(err),groups=df.group.nunique())],'12/audit'))


if __name__=='__main__':
    raw_check()
