"""Secondary MR-Hydra safeguard. Never changes the original estimates or reads labels."""
import json
import sys
import time
import subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import psutil
from measure18 import (ALL,DIR,RES,HERE,load,store,file,read,run,warm,signature,digest,
                       result_file,hashes,save)


def plan():
    stops=[]
    controls={}
    for d in ALL:
        if file(d,'stop-reference.json').exists():
            stops.append(d)
        else:
            assert result_file(d,'mrh',2).exists(), ('Wait for reference measurements',d)
            meta=load(file(d,'input-reference.npz'))[0]['input']
            key='univariate' if meta['channels']==1 else 'multivariate'
            controls.setdefault(key,d)
    assert len(controls)==2
    return {**{v:'control-'+k for k,v in controls.items()},**{k:'stopped' for k in stops}}


def target(d):
    return file(d,'batched-ref.npz')


def stage(d,step):
    file(d,'monitor-batch.txt').write_text(step)


def local(d):
    stage(d,'input')
    x,y,v,classes,mask,info=read(d)
    original=load(file(d,'input-reference.npz'))[0]
    assert original['input']==info and original['sources']==signature()
    stage(d,'warm')
    warm('reference',1 if x.shape[1]==1 else 3)
    import torch
    from aeon.transformations.collection.convolution_based._hydra import HydraTransformer
    from aeon.classification.convolution_based import MultiRocketHydraClassifier
    from sklearn.linear_model import RidgeClassifierCV
    from aeon.transformations.collection.convolution_based import MultiRocket
    previous=MultiRocket._transform
    ridge=RidgeClassifierCV.fit
    cls=MultiRocketHydraClassifier._predict
    steps=[]
    def where(name):
        steps.append(name)
        stage(d,name)
    def alternative(self,X,y=None):
        where('hydra-predict' if 'predict' in steps else 'hydra-fit')
        assert self.output_type=='tensor'
        return self._hydra.batch(torch.tensor(X).float(),batch_size=128)
    def rocket(self,X,y=None):
        where('multirocket-predict' if 'predict' in steps else 'multirocket-fit')
        return previous(self,X,y)
    def regression(self,*args,**kwargs):
        where('ridge-fit')
        return ridge(self,*args,**kwargs)
    def prediction(self,*args,**kwargs):
        where('predict')
        return cls(self,*args,**kwargs)
    with patch.object(HydraTransformer,'_transform',alternative), \
         patch.object(MultiRocket,'_transform',rocket), \
         patch.object(RidgeClassifierCV,'fit',regression), \
         patch.object(MultiRocketHydraClassifier,'_predict',prediction):
        p,record=run('mrh',x,y,v,seed=0)
    assert 'hydra-fit' in steps and 'hydra-predict' in steps and 'ridge-fit' in steps
    assert info['xhash']==digest(x) and info['vhash']==digest(v) and info['yhash']==digest(y)
    record.update(dataset=d,step='done',train=len(x),test=len(v),batch=128,seed=0,
          xhash=info['xhash'],vhash=info['vhash'],script=hashes(HERE/'batch18.py')[0])
    store(target(d),record,pred=p)
    stage(d,'done')


def stopped(d):
    return file(d,'stopped-batch.json')


def guard(d):
    if target(d).exists() or stopped(d).exists():
        return
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'worker',d]
    tic=time.perf_counter()
    stage(d,'startup')
    p=subprocess.Popen(cmd,creationflags=flags)
    h=psutil.Process(p.pid)
    peak=0
    reason=None
    while p.poll() is None:
        try:
            rss=h.memory_info().rss
            peak=max(peak,rss)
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
        rec=dict(dataset=d,reason=reason,peak_mib=peak/2**20,elapsed_s=time.perf_counter()-tic,
             step=file(d,'monitor-batch.txt').read_text(),batch=128,seed=0)
        stopped(d).write_text(json.dumps(rec))
        print('limited',rec,flush=True)
    elif code:
        raise RuntimeError((d,code))
    else:
        rec,_=load(target(d))
        print('done',d,round(rec['total_s'],3),round(rec['sampled_mib']),flush=True)


def freeze():
    pred=[]
    table=[]
    out=RES/'18'
    for d,role in plan().items():
        if stopped(d).exists():
            assert not target(d).exists()
            table.append(dict(**json.loads(stopped(d).read_text()),role=role))
            continue
        row,arrays=load(target(d))
        p=arrays['pred']
        old=load(file(d,'input-reference.npz'))[0]['input']
        assert row['xhash']==old['xhash'] and row['vhash']==old['vhash']
        assert row['hash']==digest(p) and p.shape==(old['test'],)
        row.update(role=role)
        if result_file(d,'mrh',0).exists():
            previous=load(result_file(d,'mrh',0))[1]['pred']
            row['agreement']=float(np.mean(p==previous))
        table.append(row)
        pred.append(pd.DataFrame(dict(dataset=d,case=np.arange(len(p)),mrh_batch=p)))
    res=save(table,'18/batch_log','%.14g')
    save(pd.concat(pred,ignore_index=True),'18/batch_predictions')
    save([dict(file=f,sha256=hashes(out/f)[0]) for f in ['batch_log.csv','batch_predictions.csv']],
           '18/batch_sha256')
    print(res[['dataset','role','step','agreement']].to_string(index=False))


def verify():
    out=RES/'18'
    for r in pd.read_csv(out/'batch_sha256.csv').itertuples():
        assert hashes(out/r.file)[0]==r.sha256
    plan_table=pd.read_csv(out/'batch_log.csv')
    inputs=pd.read_csv(out/'inputs.csv').set_index('dataset')
    predicted=pd.read_csv(out/'batch_predictions.csv')
    failed=pd.read_csv(out/'exclusions.csv')
    main=pd.read_csv(out/'predictions.csv')
    assert set(failed.dataset)==set(plan_table.query('role=="stopped"').dataset)
    assert not plan_table.dataset.duplicated().any()
    assert set(predicted.dataset)==set(plan_table.query('step=="done"').dataset)
    for r in plan_table.query('step=="done"').itertuples():
        u=predicted[predicted.dataset==r.dataset]
        orig=main[main.dataset==r.dataset]
        assert np.array_equal(u.case.to_numpy(),np.arange(len(orig)))
        assert r.hash==digest(u.mrh_batch.to_numpy(np.int32))
        assert r.vhash==inputs.loc[r.dataset,'vhash'] and r.xhash==inputs.loc[r.dataset,'xhash']
        if orig.mrh.notna().all():
            assert abs((u.mrh_batch.values==orig.mrh.values).mean()-r.agreement)<1.e-8
    print('batch table verified',len(plan_table),len(predicted))


if __name__=='__main__':
    if 'worker' in sys.argv:
        local(sys.argv[2])
    elif 'verify' in sys.argv:
        verify()
    else:
        for task in plan():
            guard(task)
        freeze()
