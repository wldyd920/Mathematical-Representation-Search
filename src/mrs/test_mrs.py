"""Offline runtime smoke tests. Only synthetic training examples and temporary outputs."""
from pathlib import Path
import json
import sys
import subprocess
import tempfile
import time
import numpy as np
from mrs import MRSClassifier,RECIPES,choose,clean,raw_array
from compiled import compile_layer
from circuits import Features,Kernel,rbf,mix
from project import project


def expect_error(cmd,kind=ValueError):
    try:
        cmd()
    except kind:
        return
    raise AssertionError('expected input to be rejected')


def assert_predictions(a,x):
    y=a.decision_function(x)
    assert np.isfinite(y).all()
    np.testing.assert_array_equal(a.predict(x),a.classes_[y.argmax(1)])
    diff=abs(y-np.vstack([a.decision_function(u[None]) for u in x])).max()
    assert diff<1.e-7
    return y,float(diff)


def run():
    report=[]
    rng=np.random.default_rng(1741)
    x=rng.normal(size=(28,3,45))
    y=np.tile(np.array(['a','나','c','dd']),7)
    v=rng.normal(size=(6,3,45))
    start=time.perf_counter()
    m=MRSClassifier()
    expect_error(lambda:m.predict(v))
    expect_error(lambda:m.fit(x,y,include_estimates=False))
    expect_error(lambda:MRSClassifier('abc'))
    expect_error(lambda:MRSClassifier(batch=0))
    expect_error(lambda:MRSClassifier(landmarks=-1))
    for q,l in [(x,y[1:]),(x,np.zeros(len(x))),(x,np.full(len(x),np.nan)),(x.reshape(-1),y),(x[:1],y[:1]),
                (x[:,:,:1],y),(x[:0],y[:0]),(x[:,0:0],y),(x,y[:,None]),(x,y.astype(object))]:
        expect_error(lambda:m.fit(q,l))
    with tempfile.TemporaryDirectory(prefix='mrs-runtime-') as tmp:
        root=Path(tmp)
        for limit in [13,1536]:
            for mode in ['auto','direct',*RECIPES]:
                z=MRSClassifier(mode,landmarks=limit,batch=5).fit(x,y)
                if mode=='auto':
                    assert z.recipe_==max(z.estimate(x,y),key=lambda p:p['expected_pct'])['recipe']
                if mode=='direct':
                    assert z.recipe_==max(z.candidates_,key=lambda p:p['pilot_hit_pct'])['recipe']
                assert z.report_['training_targets']==len(x)
                assert z.report_['landmarks']==min(limit,len(x))
                scores,gap=assert_predictions(z,v)
                if mode!='auto':
                    control=MRSClassifier(mode,landmarks=limit,batch=5).fit(x,y,include_estimates=False)
                    assert control.report_['forecast'] is None and control.recipe_==z.recipe_
                    assert mode=='direct' or control.report_['pilot_cases']==0
                    np.testing.assert_allclose(control.decision_function(v),scores,atol=1.e-10)
                file=root/f'model-{mode}-{limit}.npz'
                z.save(file)
                expect_error(lambda:z.save(file),FileExistsError)
                inst=MRSClassifier.load(file)
                assert np.array_equal(inst.classes_,z.classes_)
                assert inst.formula_==z.formula_
                assert abs(sum(z.weights_.values())-1.)<1.e-8
                np.testing.assert_array_equal(inst.predict(v),z.predict(v))
                np.testing.assert_allclose(inst.decision_function(v),scores,atol=1.e-10)
                expect_error(lambda:inst.predict(v[:,0]))
                expect_error(lambda:inst.predict(v[:,:,:20]))
                report.append(dict(test=mode,limit=limit,checked=len(v),largest_gap=gap,decision='same'))
            for mode in ['auto','wide_radial_C']:
                a=MRSClassifier(mode,landmarks=limit,batch=4).fit(x,y)
                path=a.export(root/f'rt-{mode}-{limit}')
                expect_error(lambda:a.export(path),FileExistsError)
                np.save(path/'query.npy',v)
                np.savez(path/'train.npz',X=x,y=y)
                for script,args in [('predict.py',['query.npy','output.npz']),('retrain.py',['train.npz','new.npz'])]:
                    subprocess.run([sys.executable,script,*args],cwd=path,check=True)
                b=MRSClassifier.load(path/'new.npz')
                val=a.decision_function(v)
                with np.load(path/'output.npz',allow_pickle=False) as f:
                    np.testing.assert_array_equal(f['labels'],a.predict(v))
                    gap=max(abs(f['scores']-val).max(),abs(b.decision_function(v)-val).max())
                assert gap<1.e-7
                np.testing.assert_array_equal(b.predict(v),a.predict(v))
                report.append(dict(test='relaunch_'+mode,limit=limit,checked=len(v),largest_gap=gap,decision='same'))
    for i,u in enumerate([x[:,0],x[:,:,:8],x[:,:,:10],np.zeros((28,10)),
                             np.repeat(x,10,axis=1),rng.normal(size=(28,1,2100)),x.copy()]):
        if i==6:
            u[2,0,:]=np.nan
            u[4,1,1::3]=np.inf
        m=MRSClassifier('base',batch=6).fit(u,np.arange(len(y))%3)
        score,gap=assert_predictions(m,u[:8])
        report.append(dict(test=f'input_{i}',limit=m.landmarks,checked=8,largest_gap=gap,decision='same'))
    # A deliberately non-centred coefficient checks both RBF centering terms.
    for n in [12,35]:
        for dim in [1,13,120]:
            a=rng.normal(size=(n,dim)); v=rng.normal(size=(20,dim))
            f=Features.fit(a);g=f.gram(v)
            h=rbf(g,g.k.diagonal(),np.sum(f.apply(v)**2,axis=1))
            z=mix([g,h])
            w=rng.random((n,3))
            fmt=compile_layer(f,w,True)
            d=float(np.max(abs(z.l@w-fmt.apply(v))))
            assert d<1.e-7
            report.append(dict(test=f'rbf_{n}_{dim}',limit=n,checked=20,largest_gap=d,decision='same'))
    print('passed cases',len(report),'max',max(q['largest_gap'] for q in report),
              'time',round(time.perf_counter()-start,3))
    return report


if __name__=='__main__':
    rows=run()
    if 'record' in sys.argv:
        from tasks import save
        save(rows,'17/runtime_checks','%.14g')
