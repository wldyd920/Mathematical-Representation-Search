"""Stage 18 prediction only, isolated CPU workers; no TEST target reads or public scores."""
import gc
import os
import json
import time
import sys
import warnings
import subprocess
from pathlib import Path
import numpy as np
import psutil
from tasks import POOLS,CACHE,RES,HERE,origin,digest,cases,new,save
from sources import hashes
from forecast import RECIPES,inputs
from estimator import load_params,predict_grid
from resources import Memory
from mrs import MRSClassifier,PORTABLE

ALL=POOLS['sealed']+POOLS['oracle']
ARM={'system':['mrs','direct',*RECIPES],'reference':['mrh']}
REPEATS={'mrs':3,'direct':3,'mrh':3}
LIMIT=1536
DIR=CACHE/'official-18'
DIR.mkdir(exist_ok=True)
FORECASTS=['mean','paper','static','mixed','landmark','pilot','time']


def file(d,*parts):
    if d not in ALL:
        raise ValueError(d)
    home=DIR/d
    home.mkdir(exist_ok=True)
    return home.joinpath(*parts)


def store(path,payload,**arrays):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez(f,meta=np.array(json.dumps(payload,allow_nan=False)),**arrays)
    tmp.replace(path)


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return json.loads(z['meta'].item()),{k:z[k] for k in z.files if k!='meta'}


def signature():
    paths=[*PORTABLE,'estimates.json','resources.py','reference17.py','tasks.py','sources.py']
    return {p:hashes(HERE/p)[0] for p in paths}


def grid_meta(x,y):
    f=inputs(x,np.eye(y.max()+1)[y])
    par=load_params()
    return {mode:predict_grid(f,par,mode).tolist() for mode in FORECASTS} | {
              'pilot_hit':(f['short'][:,0]*100).tolist()}


def read(d):
    x,y,a=new(d)
    v,ignore,b=new(d,'TEST')
    assert ignore is None and v.shape[1:]==x.shape[1:]
    lab,ids=np.unique(y,return_inverse=True)
    train=cases(x)
    test=cases(v)
    mask=np.isin(test,train)
    info=dict(dataset=d,pool='sealed' if d in POOLS['sealed'] else 'oracle',group=origin(d),
         train=len(x),test=len(v),classes=len(lab),channels=a['channels'],length=a['length'],
         seen_channels=x.shape[1],seen_length=x.shape[-1],imputed_train=int(a['imputed']),
         imputed_test=int(b['imputed']),unique_train=len(np.unique(train)),unique_test=len(np.unique(test)),
         overlap=int(mask.sum()),xhash=digest(x),yhash=digest(ids),vhash=digest(v),
         classes_hash=digest(lab),overlap_hash=digest(mask),extrapolation=bool(len(x)>768 or a['channels']>24
                                                              or a['length']>2048))
    return x,ids,v,lab,mask,info


def warm(arm,c):
    z=np.random.default_rng(1801).normal(size=(36,c,48))
    y=np.tile(np.arange(3),8)
    start=time.perf_counter()
    if arm=='reference':
        from reference17 import fit_predict
        loaded=time.perf_counter()
        p,_,_,_=fit_predict(z[:24],y,z[24:],seed=0)
    else:
        loaded=time.perf_counter()
        api=MRSClassifier('wide_radial_C').fit(z[:24],y)
        p=api.predict(z[24:])
    return dict(first_import_s=loaded-start,first_fit_predict_s=time.perf_counter()-loaded,
                channels=c,hash=digest(np.asarray(p,dtype=np.int32)))


def run(method,x,y,v,seed=0):
    if method=='mrh':
        from reference17 import fit_predict
    recipe={'mrs':'auto'}.get(method,method)
    with warnings.catch_warnings(record=True) as notices:
        gc.collect()
        with Memory() as mem:
            if method=='mrh':
                p,a,b,alpha=fit_predict(x,y,v,seed)
                chosen='MultiRocketHydraClassifier'
                info=dict(alpha=alpha)
            else:
                start=time.perf_counter()
                model=MRSClassifier(recipe).fit(x,y,include_estimates=method=='mrs')
                train=time.perf_counter()
                p=model.predict(v)
                a=train-start
                b=time.perf_counter()-train
                chosen=model.recipe_
                r=model.report_
                info=dict(alpha=r['lambda_ridge'],weights=json.dumps(r['weights']),basis=r['landmarks'],
                          all_targets=r['training_targets'],pilot_n=r['pilot_cases'],
                          input_s=r['pilot_and_input_s'],model_s=r['model_s'],
                          estimate=None if r['forecast'] is None else r['forecast']['expected_pct'],
                          post=None if r['after_fit'] is None else r['after_fit']['expected_pct'],
                          coefficient_bytes=sum(h.nbytes for layer in model.layers_.values() for h in layer.arrays().values()))
                assert r['training_targets']==len(x)
                if r['forecast']:
                    for k in ['lower_pct','upper_pct','fit_seconds','lower_seconds','upper_seconds']:
                        info[k]=r['forecast'][k]
    assert p.shape==(len(v),) and np.all(np.isin(p,np.unique(y)))
    p=np.asarray(p,dtype=np.int32)
    return p,dict(method=method,recipe=chosen,fit_s=a,predict_s=b,total_s=a+b,hash=digest(p),
            sampled_mib=mem.sampled_mib,start_mib=mem.start_mib,increment_mib=mem.increment_mib,
            process_mib=mem.process_mib,warnings='|'.join(sorted(set(w.category.__name__ for w in notices))),**info)


def order(arm,i):
    seq=[]
    for r in range(3):
        names=[k for k in ARM[arm] if r<REPEATS.get(k,1)]
        seq.extend((k,r) for k in np.roll(names,(i+r)%len(names)).tolist())
    return seq


def result_file(d,m,r,limited=False):
    return file(d,('limited-' if limited else '')+m+f'-{r}.npz')


def worker(arm,i,limited=False):
    from routing import subset
    d=ALL[i]
    start=time.perf_counter()
    x,y,v,lab,mask,info=read(d)
    inputs_s=time.perf_counter()-start
    if limited:
        ids=subset(y,LIMIT,1704)
        assert len(ids)<len(y)
        x=x[ids]
        y=y[ids]
    prep=warm(arm,1 if x.shape[1]==1 else 3)
    if limited:
        prep['sample']=digest(ids)
    else:
        meta_file=file(d,'input-'+arm+'.npz')
        if meta_file.exists():
            previous,_=load(meta_file)
            assert previous['input']==info
        else:
            descriptor=grid_meta(x,y) if arm=='system' else None
            store(meta_file,dict(input=info,preparation=prep,input_s=inputs_s,
                    forecast=descriptor,sources=signature()),classes=lab,overlap=mask)
    sequence=order(arm,i) if not limited else [(a,0) for a in ['mrs','mrh']]
    print('ready',arm,d,len(x),v.shape,limited,flush=True)
    base_x=digest(x)
    for k,(m,r) in enumerate(sequence):
        path=result_file(d,m,r,limited)
        if path.exists():
            record,old=load(path)
            assert record['hash']==digest(old['pred']) and record['xhash']==base_x
            continue
        p,record=run(m,x,y,v)
        assert digest(v)==info['vhash'] and digest(x)==base_x
        if r:
            first,prior=load(result_file(d,m,0,limited))
            assert first['hash']==record['hash'] and np.array_equal(prior['pred'],p),(d,m,r,'random drift')
        record.update(dataset=d,group=info['group'],pool=info['pool'],sequence=k,repetition=r,xhash=base_x,
                    yhash=digest(y),vhash=info['vhash'],fit=len(x),test=len(v),limited=limited)
        store(path,record,pred=p)
        print(i+1,d,m,r,record['recipe'],round(record['total_s'],3),round(record['sampled_mib']),flush=True)


def guarded(arm,i,limited=False):
    opts=['--worker',arm,str(i)]+(['limited'] if limited else [])
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),*opts]
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    proc=subprocess.Popen(cmd,creationflags=flags)
    handle=psutil.Process(proc.pid)
    reason=None
    peak=0
    while proc.poll() is None:
        try:
            rss=handle.memory_info().rss
            available=psutil.virtual_memory().available
            peak=max(peak,rss)
            if rss>9*2**30 or (available<8*2**30 and rss>2*2**30):
                reason='9GiB-worker' if rss>9*2**30 else '8GiB-system-reserve'
                proc.terminate()
                break
        except psutil.NoSuchProcess:
            break
        try:
            proc.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            pass
    code=proc.wait()
    if reason:
        return dict(reason=reason,peak_mib=peak/2**20,arm=arm,dataset=ALL[i],limited=limited)
    if code!=0:
        raise RuntimeError((arm,ALL[i],code))
    return None


def go(arm,indices):
    for i in indices:
        d=ALL[i]
        if file(d,'input-'+arm+'.npz').exists() and all(result_file(d,k,r).exists() for k,r in order(arm,i)):
            continue
        stopped=file(d,'stop-'+arm+'.json')
        if stopped.exists():
            why=json.loads(stopped.read_text())
        else:
            why=guarded(arm,i)
        if why:
            print('limit',why,flush=True)
            stopped.write_text(json.dumps(why))
            info=load(file(d,'input-'+arm+'.npz'))[0]['input']
            if info['train']>LIMIT:
                stop=guarded('reference',i,True)
                if stop:
                    raise RuntimeError(stop)
    print('finished',arm,flush=True)


if __name__=='__main__':
    if '--worker' in sys.argv:
        worker(sys.argv[2],int(sys.argv[3]),'limited' in sys.argv)
    else:
        keys=sys.argv[2:]
        go(sys.argv[1],[ALL.index(d) for d in keys] if keys else range(len(ALL)))
