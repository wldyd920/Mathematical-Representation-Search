"""A storage-only MR-Hydra cross-check. Never reads TEST targets or public results."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import gc
import json
import hashlib
import subprocess
import sys
import time
import psutil
import numpy as np
import pandas as pd
from measure18 import ALL,RES,HERE,store,load,read,run,warm,file,signature,save,result_file,hashes,digest
from batch18 import target as previous

OUT=RES/'18'
SRC={'_ridge':'6a524106778f45cc4f9bf39b7e7ace8bdeb073d741376e494952110cd28e8794',
     '_base':'6d9f6db871de234274264e7fbf32e90ceef99a66504f79dcddd161ebd643c4d6'}


def version():
    import sklearn
    from sklearn.linear_model import _ridge,_base
    assert sklearn.__version__=='1.4.1.post1'
    for key,m in [('_ridge',_ridge),('_base',_base)]:
        text=Path(m.__file__).read_text(encoding='utf-8')
        assert hashlib.sha256(text.encode()).hexdigest()==SRC[key],key


def compact_fit(clf,X,y):
    """Mutate only an owned disposable design matrix, never the time series."""
    from sklearn.linear_model import _ridge
    assert X.dtype==np.float64 and X.flags.owndata and X.flags.c_contiguous
    assert not np.shares_memory(X,y)
    entering=_ridge._RidgeGCV.fit
    rescale=_ridge._rescale_data
    used=[]
    def no_copy(self,x,t,sample_weight=None):
        assert np.shares_memory(x,X)
        used.append('center')
        self.copy_X=False
        return entering(self,x,t,sample_weight=sample_weight)
    def same_buffer(x,t,sample_weight,inplace=False):
        assert np.shares_memory(x,X) and np.all(sample_weight==1)
        assert not np.shares_memory(t,y)
        used.append('scale')
        a,b,w=rescale(x,t,sample_weight,inplace=True)
        assert np.shares_memory(a,X)
        return a,b,w
    with patch.object(_ridge._RidgeGCV,'fit',no_copy),patch.object(_ridge,'_rescale_data',same_buffer):
        clf.fit(X,y)
    assert used==['center','scale']
    return clf


@contextmanager
def storage(step):
    """Keep the upstream transformers, classifier, response coding and prediction path."""
    import torch
    from aeon.classification.convolution_based import _mr_hydra as mod
    klass=mod.MultiRocketHydraClassifier
    train=klass._fit
    classifier=mod.RidgeClassifierCV
    class Deferred:
        def __init__(self,*args,**kwargs):
            self.clf=classifier(*args,**kwargs)
        def fit(self,design,response):
            # Return from the upstream _fit frame, releasing both transformer arrays.
            self.X,self.y=design,response
            return self
    def grouped(self,x,y=None):
        assert self.output_type=='tensor'
        return self._hydra.batch(torch.tensor(x).float(),batch_size=128)
    def fit(self,x,y):
        step('feature-fit')
        with patch.object(mod,'RidgeClassifierCV',Deferred):
            train(self,x,y)
        holder=self.classifier
        assert isinstance(holder,Deferred)
        gc.collect()
        step('convert')
        work=np.asarray(holder.X,dtype=np.float64,order='C')
        del holder.X
        gc.collect()
        step('ridge-fit')
        self.classifier=compact_fit(holder.clf,work,holder.y)
        step('predict')
        return self
    with patch.object(mod.HydraTransformer,'_transform',grouped),patch.object(klass,'_fit',fit):
        yield


def test():
    from sklearn.linear_model import RidgeClassifierCV
    from reference17 import fit_predict
    version()
    rng=np.random.default_rng(1805)
    outcomes=[]
    for groups in (2,5):
        for n,p,scale in [(37,512,0.),(146,903,0.),(154,2307,0.),(129,768,1.),(112,301,6.)]:
            x=rng.standard_normal((n,p)).astype(np.float32)
            x[:,1]=x[:,0]
            x[:,5]=1
            y=np.arange(n)%groups
            if scale:
                x+=scale*rng.standard_normal((groups,p)).astype(np.float32)[y]
            test=rng.standard_normal((40,p)).astype(np.float32)
            def new():
                return RidgeClassifierCV(alphas=np.logspace(-3,3,10))
            base=new().fit(x,y)
            lean=compact_fit(new(),x.astype(np.float64),y)
            assert base.alpha_==lean.alpha_
            diffs=[]
            for k in ['coef_','intercept_','best_score_','decision_function']:
                a=getattr(base,k);b=getattr(lean,k)
                if callable(a):
                    a=a(test);b=b(test)
                diffs.append(float(np.max(abs(np.asarray(a)-np.asarray(b)))))
                np.testing.assert_allclose(a,b,rtol=1.e-8,atol=1.e-8)
            assert np.array_equal(base.predict(test),lean.predict(test))
            outcomes.append(dict(check='fixed',train=n,test=len(test),features=p,classes=groups,signal=scale,
                      max_coefficient=diffs[0],max_intercept=diffs[1],max_score=diffs[2],max_decision=diffs[3],
                      alpha=base.alpha_,agreement=1.))
        train=rng.normal(size=(144,1 if groups==2 else 3,32))
        valid=rng.normal(size=(52,train.shape[1],32))
        y=np.arange(len(train))%groups
        a,_,_,v=fit_predict(train,y,valid,0)
        with storage(lambda _:None):
            b,_,_,w=fit_predict(train,y,valid,0)
        assert v==w and np.array_equal(a,b)
        outcomes.append(dict(check='end-to-end',train=len(train),test=len(valid),classes=groups,alpha=v,agreement=1.))
    frame=save(outcomes,'18/storage_checks','%.14g')
    assert frame.alpha.nunique()>=2
    print(frame.to_string(index=False))


def progress(d,step):
    file(d,'storage-step.txt').write_text(step)


def target(d):
    return file(d,'storage-mrh.npz')


def stop(d):
    return file(d,'storage-limit.json')


def worker(d):
    version()
    progress(d,'input')
    x,y,v,cls,overlap,info=read(d)
    a=load(file(d,'input-reference.npz'))[0]
    assert info==a['input'] and a['sources']==signature()
    progress(d,'warm')
    warm('reference',1 if x.shape[1]==1 else 3)
    with storage(lambda s:progress(d,s)):
        p,record=run('mrh',x,y,v,0)
    for key,h in [('xhash',x),('vhash',v),('yhash',y)]:
        assert digest(h)==info[key]
        record[key]=info[key]
    record.update(dataset=d,train=len(x),test=len(v),seed=0,step='done',pool=info['pool'],group=info['group'],
              script=hashes(HERE/'storage18.py')[0])
    store(target(d),record,pred=p)
    progress(d,'done')


def guard(d):
    if target(d).exists() or stop(d).exists():
        return
    progress(d,'startup')
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    t=time.perf_counter()
    p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'worker',d],creationflags=flags)
    h=psutil.Process(p.pid)
    reason=None;peak=0
    while p.poll() is None:
        try:
            rss=h.memory_info().rss
            peak=max(rss,peak)
            if rss>9*2**30 or (psutil.virtual_memory().available<8*2**30 and rss>2*2**30):
                reason='9GiB-worker' if rss>9*2**30 else '8GiB-system-reserve'
                p.terminate()
                break
        except psutil.NoSuchProcess:
            break
        try:
            p.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            pass
    code=p.wait()
    if reason:
        row=dict(dataset=d,reason=reason,peak_mib=peak/2**20,
                    step=file(d,'storage-step.txt').read_text(),elapsed_s=time.perf_counter()-t)
        stop(d).write_text(json.dumps(row))
        print(row,flush=True)
    elif code:
        raise RuntimeError((d,code))
    else:
        a,_=load(target(d))
        print(d,a['step'],round(a['total_s'],2),round(a['sampled_mib']),flush=True)


def freeze():
    predictions=[];summary=[]
    for d in ALL:
        if stop(d).exists():
            assert not target(d).exists()
            summary.append(json.loads(stop(d).read_text()))
            continue
        a,p=load(target(d))
        b=load(file(d,'input-reference.npz'))[0]['input']
        assert all(a[k]==b[k] for k in ['dataset','train','test','xhash','vhash','yhash'])
        assert a['hash']==digest(p['pred']) and a['script']==hashes(HERE/'storage18.py')[0]
        assert p['pred'].shape==(b['test'],) and ((p['pred']>=0)&(p['pred']<b['classes'])).all()
        for tag,path in [('original',result_file(d,'mrh',0)),('batch',previous(d))]:
            if path.exists():
                q,v=load(path)
                a[tag+'_matches']=int((p['pred']==v['pred']).sum())
                a[tag+'_same_alpha']=bool(a['alpha']==q['alpha'])
                a[tag+'_n']=len(v['pred'])
        summary.append(a)
        predictions.append(pd.DataFrame(dict(dataset=d,case=np.arange(b['test']),mrh_storage=p['pred'])))
    z=save(summary,'18/storage_log','%.14g')
    save(pd.concat(predictions,ignore_index=True),'18/storage_predictions')
    names=['storage_predictions.csv','storage_log.csv','storage_checks.csv']
    entries=[dict(file=f,sha256=hashes(OUT/f)[0]) for f in names]
    entries.append(dict(file='src/mrs/storage18.py',sha256=hashes(HERE/'storage18.py')[0]))
    save(entries,'18/storage_sha256')
    print('measured',len(predictions),'of',len(ALL))
    for t in ('original','batch'):
        print(t,z[t+'_matches'].sum(),z[t+'_n'].sum(),z[t+'_same_alpha'].value_counts().to_dict())


if __name__=='__main__':
    if 'worker' in sys.argv:
        worker(sys.argv[2])
    elif 'test' in sys.argv:
        test()
    else:
        assert (OUT/'storage_checks.csv').exists()
        for d in ALL:
            guard(d)
        freeze()
