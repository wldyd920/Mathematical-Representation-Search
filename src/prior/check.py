"""Validate cohort separation, score arithmetic, routing and implementation parity."""
from inputs import np,pd,OUT,CACHE,TASKS,L,hashlib
from shortlist import Prior
from routed import RoutedSearch
from reuse import export,StoredPrior
from evaluate_prior import EXCLUDE,raw,labels
from conditional import route
from tempfile import TemporaryDirectory
from pathlib import Path

def get(name):return pd.read_csv(OUT/(name+'.csv'))
def run():
    old=get('history');cv=get('cv')
    assert len(old)==1128 and old.dataset.nunique()==94 and old.group.nunique()==87
    assert not set(TASKS)&set(L) and not (set(TASKS)|set(L))&set(old.dataset)
    assert cv.groupby('group').fold.nunique().max()==1
    dev=get('development')
    a=dev[['prediction3','prediction4','prediction6']].mean()
    assert a.prediction3>=max(a)-.5
    for stem,names in [('sources',TASKS),('l_sources',L)]:
        src=get(stem)
        assert set(src.file)=={f'{d}_{p}.ts' for d in names for p in ['TRAIN','TEST']}
        for r in src.itertuples():assert hashlib.sha256((CACHE/r.file).read_bytes()).hexdigest()==r.sha256
    data=pd.concat([get('multi'),get('uni')],ignore_index=True)
    assert list(data.dataset)==list(TASKS) and data.offline_datasets.eq(85).all()
    assert (data.prediction_forms==21).all() and (data.full_forms==61).all()
    assert data.prediction_families.eq(3).all() and data.prediction_s.gt(0).all()
    for domain in ('multi','uni'):
        ranks=get(domain+'_ranking')
        assert ranks.groupby('dataset').chosen.sum().eq(3).all()
        np.testing.assert_allclose(get(domain+'_weights').groupby('dataset').weight.sum(),1,atol=1.e-8)
    ck=get('comparison')
    ext=get('l_comparison')
    assert list(ext.dataset)==list(L)
    for df,ref,score,best,n in [(ck,get('public'),'prediction','public_best','tests'),
                                (ext,get('l_public'),'conditional','best','test')]:
        high=ref.groupby('dataset').accuracy.max()
        np.testing.assert_allclose(df[best],df.dataset.map(high),equal_nan=True)
        np.testing.assert_allclose(df.gap,df[score]-df[best],equal_nan=True,atol=1e-7)
        for col in [score,'fixed','full']:
            hits=df[col]*df[n]/100
            np.testing.assert_allclose(hits,hits.round(),atol=1e-6)
    for r in ext.itertuples():
        assert route((r.train,r.channels,r.length))==r.path
        assert abs(getattr(r,r.path)-r.conditional)<1.e-7
    for row in get('summary').query('scope=="all"').itertuples():
        np.testing.assert_allclose(row.speed,np.median(data[row.control+'_s']/data.prediction_s))
        np.testing.assert_allclose(row.diff,(data.prediction-data[row.control]).mean())
    assert get('engineering').groupby(['dataset','method']).size().eq(3).all()
    assert get('repeat').groupby('dataset').size().eq(3).all()
    assert get('reuse').max_error.max()<1.e-12
    print('Split identities, checksums, ranks, weights, accuracy and time tables OK')

    prior=Prior(EXCLUDE)
    with TemporaryDirectory() as folder:
        path=Path(folder)/'trees.npz'
        export(prior,path)
        other=StoredPrior(path)
        for d in ['BirdChicken','IRDS-EFL','Lightning2']:
            x,y,_=raw(d,'TRAIN');v,t,_=raw(d,'TEST')
            model=RoutedSearch(other).fit(x,y)
            scores=prior.score(x,labels(y),v,3)[0]
            np.testing.assert_allclose(scores,model.decision_function(v),atol=1.e-7)
            ix=np.arange(len(v))[::-2]
            np.testing.assert_allclose(scores[ix],model.decision_function(v[ix]),atol=1.e-7)
            np.testing.assert_allclose(100*np.mean(model.predict(v)==t),data.set_index('dataset').loc[d,'prediction'])
    print('Offline tree reload and predictions on reordered subsets OK')

if __name__=='__main__':run()
