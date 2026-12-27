"""Refit the frozen MRS on each sensitivity split. No algorithm updates or query labels."""
import json
import sys
import time
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from measure18 import read,run,warm,load,store,signature,RES,CACHE,digest,save
from splits18 import gate,labels,split,OUT,SCOPE
from sources import hashes

ROOT=CACHE/'repeat-18'


def panels():
    s=pd.read_csv(OUT/'split_checks.csv')
    assert (s.class_difference==0).all() and set(s.dataset)==set(SCOPE)
    assert (s.groupby(['dataset','protocol']).size()==30).all()
    assert not s.duplicated(['dataset','protocol','resample']).any()
    return s


def folder(d,style,k):
    assert d in SCOPE and style in ['tiger','python'] and 0<k<30
    directory=ROOT/d/style
    directory.mkdir(exist_ok=True,parents=True)
    return directory/f'{k:02}.npz'


def check_model():
    code=pd.read_csv(OUT/'code.csv').set_index('path')
    sig=signature()
    assert all(code.loc['src/mrs/'+s,'sha256']==v for s,v in sig.items())
    return digest(np.asarray(list(sorted(sig.items()))))


def ready(q,meta,ver):
    assert meta['hash']==digest(q) and meta['version']==ver
    assert q.shape==(meta['test'],)
    return meta


def one(d,lane):
    frame=panels()
    rows=frame[(frame.dataset==d)&(frame['resample']>0)&(frame['resample']%2==lane)]
    version=check_model()
    x,y,v,cls,overlap,info=read(d)
    Y,n,_=labels(d)
    assert n==len(x) and np.array_equal(Y[:n],y)
    src=pd.read_csv(OUT/'inputs.csv').set_index('dataset').loc[d]
    for key in ['xhash','vhash','yhash','classes_hash']:
        assert info[key]==src[key]
    X=np.concatenate([x,v],axis=0)
    del x,v
    warm('system',1 if X.shape[1]==1 else 3)
    for r in rows.itertuples():
        k=r.resample
        i,j=split(d,k,Y,n,r.protocol)
        assert r.pooled_yhash==digest(Y) and r.training_only==digest(Y[i])
        assert r.train_hash==digest(i) and r.test_hash==digest(j)
        path=folder(d,r.protocol,k)
        if path.exists():
            meta,arr=load(path)
            ready(arr['pred'],meta,version)
            assert meta['train_hash']==r.train_hash and meta['test_hash']==r.test_hash
            continue
        # Query targets are never passed to the predictor.
        q,meta=run('mrs',X[i],Y[i],X[j],seed=0)
        meta.update(dataset=d,protocol=r.protocol,resample=k,train=len(i),test=len(j),
                    group=r.group,version=version,train_hash=r.train_hash,test_hash=r.test_hash)
        ready(q,meta,version)
        store(path,meta,pred=q)
        print(d,r.protocol,k,meta['recipe'],round(meta['total_s'],2),flush=True)


def guard(d,lane):
    opts=[sys.executable,'-u',str(Path(__file__).resolve()),'run',d,str(lane)]
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    p=subprocess.Popen(opts,creationflags=flags)
    h=psutil.Process(p.pid)
    while p.poll() is None:
        try:
            rss=h.memory_info().rss
            if rss>9*2**30 or (psutil.virtual_memory().available<8*2**30 and rss>2*2**30):
                p.terminate()
                p.wait()
                raise MemoryError((d,lane,rss))
        except psutil.NoSuchProcess:
            break
        try:
            p.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            pass
    if p.wait()!=0:
        raise RuntimeError((d,lane,p.returncode))


def lane(number):
    assert number in (0,1)
    gate()
    frame=panels()
    check_model()
    for d in SCOPE:
        rows=frame[(frame.dataset==d)&(frame['resample']>0)&(frame['resample']%2==number)]
        if not all(folder(d,r.protocol,r.resample).exists() for r in rows.itertuples()):
            print('begin',d,number,flush=True)
            guard(d,number)
    print('finished',number,flush=True)


def freeze():
    gate()
    version=check_model()
    original=pd.read_csv(OUT/'predictions.csv')
    log=pd.read_csv(OUT/'commitments.csv')
    out=[]
    q=panels()
    for r in q.itertuples():
        d=r.dataset;k=r.resample
        if k==0:
            pred=original[original.dataset==d].mrs.to_numpy(np.int32)
            a=log[(log.dataset==d)&(log.method=='mrs')&~log.limited]
            assert len(a)==3 and a.hash.nunique()==1 and digest(pred)==a.hash.iloc[0]
            row=dict(dataset=d,protocol=r.protocol,resample=k,train=r.train,test=r.test,
                group=r.group,version=version,train_hash=r.train_hash,test_hash=r.test_hash,
                hash=digest(pred),recipe=a.recipe.iloc[0],estimate=a.estimate.iloc[0],
                total_s=a.total_s.median(),pilot_n=a.pilot_n.iloc[0],basis=a.basis.iloc[0])
        else:
            m,p=load(folder(d,r.protocol,k))
            pred=p['pred']
            ready(pred,m,version)
            fields='dataset group protocol resample train test version train_hash test_hash hash recipe estimate total_s pilot_n basis'
            row={k:m[k] for k in fields.split()}
        for col in ['dataset','protocol','resample','train','test','train_hash','test_hash']:
            assert row[col]==getattr(r,col)
        assert pred.shape==(r.test,) and (pred>=0).all() and (pred<r.classes).all()
        row['predictions']=' '.join(map(str,pred))
        out.append(row)
    v=save(out,'18/repeat_predictions','%.14g')
    print('frozen',len(v),'folds',len(v.dataset.unique()),'tasks',v.test.sum(),'queries')
    save([dict(file=k,sha256=hashes(OUT/k)[0]) for k in ['split_checks.csv','repeat_predictions.csv']],
            '18/repeat_sha256')


if __name__=='__main__':
    if sys.argv[1]=='run':
        one(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='freeze':
        freeze()
    else:
        lane(int(sys.argv[1]))
