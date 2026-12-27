"""Stage 12.5, phase 1. Commitments are derived before reading any official TEST target."""
from tasks import (np,pd,CACHE,RES,POOLS,FIXED,origin,new,save,digest,cases,time,sys,NAMES)
from screen import run,old_rankers,stratified
from diagnose import G,read_data
from shrinkage import fit_tree
import gc
import json
import psutil
from collections import defaultdict

STAGE=CACHE/'probe-v1'
STAGE.mkdir(exist_ok=True)
LOCKED = ('mrs12','fixed','legacy','full')
AUX = ('stop','corrected','pilot','random')
ALL = POOLS['probe']+POOLS['paper']


def experiment_order(index,disjoint):
    # Rotate both position and order, without sharing feature banks.
    queue=[]
    for r in range(3):
        algorithms = list(LOCKED)+(list(AUX) if r==0 else [])
        if r==0 and disjoint:
            algorithms.append('size85')
        queue.extend((m,r) for m in np.roll(algorithms,(index+r)%len(algorithms)).tolist())
    return queue


def predict_one(d,models,source,idx):
    x,y,a=new(d)
    v,none,b=new(d,'TEST')
    assert none is None and v.shape[1:]==x.shape[1:]
    pool='probe' if d in POOLS['probe'] else 'paper'
    disjoint=origin(d) not in G
    lab=np.unique(y)
    rand=np.random.default_rng(1250+idx).choice(NAMES,3,replace=False)
    fit=stratified(y)
    hx,hv=cases(x),cases(v)
    common=np.isin(hv,hx)
    meta=dict(dataset=d,group=origin(d),pool=pool,train=len(x),test=len(v),classes=len(lab),
              channels=a['channels'],length=a['length'],seen_channels=x.shape[1],seen_length=x.shape[2],
              imputed=a['imputed']+b['imputed'],overlap=int(common.sum()),
              fit_overlap=int(np.isin(hv,hx[fit]).sum()),test_repeated=len(v)-len(np.unique(hv)),
              disjoint=bool(disjoint),meta_n=source,training_rows=digest(fit))
    predictions={}
    details=[]
    for step,(method,rep) in enumerate(experiment_order(idx,disjoint)):
        gc.collect()
        result,info=run(method,x,y,v,models,rand)
        if method in predictions:
            assert np.array_equal(predictions[method],result)
        else:
            predictions[method]=result
        details.append(dict(**meta,method=method,order=step,rep=rep,hash=digest(result),**info))
        print(d,method,rep,round(info['seconds'],3),flush=True)
    p=STAGE/(d+'.npz')
    with p.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,**predictions,classes=lab,overlap=common,log=json.dumps(details))
    p.with_suffix('.part').replace(p)


def locked():
    return all((STAGE/(d+'.npz')).exists() for d in ALL)


def commits():
    rows=[]
    for d in ALL:
        with np.load(STAGE/(d+'.npz'),allow_pickle=False) as z:
            log=json.loads(str(z['log']))
            for item in log:
                assert digest(z[item['method']])==item['hash']
            rows+=log
    return rows


def fit(g,features,target):
    tic=time.perf_counter()
    m=old_rankers(g)
    other=time.perf_counter()
    tr=np.flatnonzero(G!=g)
    assert g not in G[tr]
    m['mrs12']=fit_tree(features,tr,target,G)
    done=time.perf_counter()
    if g is None:
        ids=np.random.default_rng(1250).permutation(tr)[:85]
        m['size85']=fit_tree(features,ids,target,G)
    return m,dict(excluded=g or 'disjoint',meta_n=len(tr),sources=len(set(G[tr])),
                  old_pair_s=other-tic,tree_s=done-other,size85_s=time.perf_counter()-done)


def main():
    blocks,target,*_=read_data()
    groups=defaultdict(list)
    for d in ALL:
        g=origin(d)
        groups[g if g in G else None].append(d)
    metadata=STAGE/'fits.json'
    log=json.loads(metadata.read_text()) if metadata.exists() else []
    for g,ds in groups.items():
        todo=[d for d in ds if not (STAGE/(d+'.npz')).is_file()]
        if not todo:
            continue
        models,entry=fit(g,blocks,target)
        log.append(entry)
        metadata.write_text(json.dumps(log))
        for d in todo:
            print('predicting',d,flush=True)
            predict_one(d,models,entry['meta_n'],ALL.index(d))
    assert locked()
    save(commits(),'12/test_predictions')
    save(log,'12/meta_training')
    print('Predictions frozen on',len(ALL),'tasks, no TEST labels read')


if __name__=='__main__':
    main()
