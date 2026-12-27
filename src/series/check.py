"""Regression tests for expression replay, serialization, and reported results."""
from series_model import SeriesSearch,kernel
from bench import run_model,data,metric,np,pd,atoms,extra,evaluate,OUT
from compare import intervals
from dataio import G,H,U,T
from tempfile import TemporaryDirectory
from pathlib import Path
from scipy.stats import binomtest

def check_replay():
    rng=np.random.default_rng(123)
    y=np.array(['a','b','c']*8)
    for c in (1,3):
        x=rng.normal(size=(24,c,32));v=rng.normal(size=(11,c,32))
        Y=np.eye(3)[np.unique(y,return_inverse=True)[1]]
        bank=atoms(x,v);bank.update(extra(x,v))
        def audit(f,g):
            replay=kernel(f.formula,bank)
            for key in ('k','l','diag'):
                np.testing.assert_allclose(getattr(g,key),getattr(replay,key),atol=1e-10)
        evaluate(bank,Y,audit=audit)
        truth=run_model('check',x,Y,v)[0]['F']
        if c==1:x=x[:,0];v=v[:,0]
        m=SeriesSearch().fit(x,y)
        with TemporaryDirectory() as temp:
            path=Path(temp)/'weights.npz'
            m.save(path)
            loaded=SeriesSearch.load(path)
            assert loaded.formula==m.formula
            np.testing.assert_allclose(loaded.decision_function(v),truth,atol=1.e-8)
            np.testing.assert_array_equal(loaded.predict(v[::-1]),np.unique(y)[truth[::-1].argmax(1)])
    print('Kernel expression replay, single/multichannel models and reload OK')

def check_eye():
    x,Y,v,t=data('EyesOpenShut','g')
    m=SeriesSearch().fit(x,Y.argmax(1))
    pred=m.predict(v)
    np.testing.assert_array_equal(pred,pd.read_csv(OUT/'eye_predictions.csv').F)
    assert (pred==t).sum()==30
    print('EEG 30/42 and stored predictions match')

def check_results():
    def get(k):return pd.read_csv(OUT/(k+'.csv')).set_index('dataset')
    f=get('f')
    np.testing.assert_allclose(f.D,get('d')['all'],atol=1e-7)
    assert f[['D','E','top5','mix0','mix0.1','mix1']].mean().idxmax()=='mix0.1'
    for tag,names in [('g',G),('h',H),('u',U),('transfer',T)]:
        df=get(tag);ref=get(tag+'_reference');tab=get(tag+'_comparison')
        assert list(df.index)==list(ref.index)==list(names)
        assert df.index.intersection(f.index).empty
        hits=df[list('CDEF')].mul(df.test/100.,axis=0)
        np.testing.assert_allclose(hits,hits.round(),atol=1e-6)
        np.testing.assert_allclose(ref.max(axis=1),tab.best)
        np.testing.assert_allclose(tab.gap,df.F-tab.best,atol=1e-6)
        np.testing.assert_allclose(get(tag+'_weights').groupby(level=0).weight.sum(),1.,atol=1e-8)
        assert tab.incompatible_counts.sum()==0
    d=get('g')
    ci=pd.read_csv(OUT/'g_interval.csv').iloc[0]
    np.testing.assert_allclose(intervals(d.F-d.C),[ci.lo,ci.hi])
    assert not ci.passed and list(get('g_comparison').query('gap>0').index)==['EyesOpenShut']
    eye=get('g_reference').loc['EyesOpenShut']
    assert eye.count()==32 and abs(eye.max()*42/100-25)<1.e-7
    p=[binomtest(30-both,55-2*both,.5).pvalue for both in range(13,26)]
    np.testing.assert_allclose([min(p),max(p)],[.0625,.45825831964612])
    assert get('table').table_changed.sum()==0
    check=get('eye_fixed').loc['EyesOpenShut']
    np.testing.assert_allclose([check.F,check.pair,check.triple],100*np.array([30,33,31])/42)
    assert set(get('transfer').index).isdisjoint(set([*G,*H,*U]))
    print('Numerical summaries, ranks, intervals and weights OK')

if __name__=='__main__':
    check_replay();check_eye();check_results()
