"""Stability of the original three high scores. No official test targets in fitting."""
from pathlib import Path
import sys
import subprocess
import numpy as np
import psutil
from lock18 import verify,PHASE
from measure18 import run,read,store,load,warm,save,CACHE,digest
from repeat18 import check_model
from score18 import rd
from sources import hashes

TARGETS=['EigenWorms','UCDHE-Rowing-MC','TactileTextureRecognition']
CONTROL='wide_radial_C'
ROOT=CACHE/'stability-18'
SEEDS=range(18001,18021)


def subsample(y,seed):
    assert seed in SEEDS
    r=np.random.default_rng(seed)
    keep=np.ones(len(y),dtype=bool)
    for c in np.unique(y):
        ids=np.flatnonzero(y==c)
        keep[r.permutation(ids)[:len(ids)//10]]=False
    i=np.flatnonzero(keep).astype(np.int64)
    assert np.array_equal(np.bincount(y[i]),np.bincount(y)-np.bincount(y)//10)
    return i


def timed_pair(x,y,v):
    p,m=run('mrs',x,y,v,seed=0)
    if m['recipe']==CONTROL:
        f=p.copy()
    else:
        f,a=run(CONTROL,x,y,v,seed=0)
        assert a['recipe']==CONTROL
    info=dict(recipe=m['recipe'],basis=m['basis'],estimate=m['estimate'],pred_hash=digest(p),
              fixed_hash=digest(f),train=len(y),test=len(v),label_count=len(np.unique(y)))
    return info,p,f


def encode(p):
    return ' '.join(map(str,p))


def decode(sequence,n,sha):
    p=np.fromstring(sequence,sep=' ',dtype=np.int32)
    assert p.shape==(n,) and digest(p)==sha
    return p


def validate(m,p,f,i,d,seed,version):
    assert (d,seed,version)==(m['dataset'],m['seed'],m['version'])
    assert digest(i)==m['index_hash'] and m['train']==len(i)
    for pred,k in [(p,'pred_hash'),(f,'fixed_hash')]:
        assert digest(pred)==m[k] and pred.shape==(m['test'],)
        assert pred.min()>=0 and pred.max()<m['label_count']
    if m['recipe']==CONTROL:
        assert np.array_equal(p,f)


def path(d,seed):
    assert d in TARGETS and seed in SEEDS
    home=ROOT/d
    home.mkdir(parents=True,exist_ok=True)
    return home/f'{seed}.npz'


def run_batch(d,side):
    assert side in (0,1)
    version=check_model()
    x,y,v,_,_,info=read(d)
    source=rd('inputs').set_index('dataset').loc[d]
    assert all(info[k]==source[k] for k in ('xhash','yhash','vhash','classes_hash'))
    warm('system',3)
    for seed in SEEDS:
        if seed%2!=side:
            continue
        i=subsample(y,seed)
        file=path(d,seed)
        if file.exists():
            m,p=load(file)
            validate(m,p['pred'],p['fixed'],i,d,seed,version)
            continue
        m,p,f=timed_pair(x[i],y[i],v)
        m.update(dataset=d,seed=seed,index_hash=digest(i),version=version)
        validate(m,p,f,i,d,seed,version)
        store(file,m,pred=p,fixed=f)
        print(d,seed,m['recipe'],len(i),flush=True)


def guarded(file,*args):
    cmd=[sys.executable,'-u',str(Path(file).resolve()),'worker',*map(str,args)]
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    p=subprocess.Popen(cmd,creationflags=flags)
    h=psutil.Process(p.pid)
    while p.poll() is None:
        try:
            rss=h.memory_info().rss
            if rss>9*2**30 or (psutil.virtual_memory().available<8*2**30 and rss>2*2**30):
                p.terminate()
                p.wait()
                raise MemoryError((args,rss))
        except psutil.NoSuchProcess:
            break
        try:
            p.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            pass
    if p.wait()!=0:
        raise RuntimeError((args,p.returncode))


def freeze():
    version=check_model()
    records=[]
    for d in TARGETS:
        y=read(d)[1]
        for seed in SEEDS:
            m,p=load(path(d,seed))
            i=subsample(y,seed)
            validate(m,p['pred'],p['fixed'],i,d,seed,version)
            records.append(dict(**m,pred=encode(p['pred']),fixed=encode(p['fixed'])))
    table=save(records,'18/stability_predictions','%.14g')
    save([dict(file='stability_predictions.csv',sha256=hashes(PHASE/'stability_predictions.csv')[0])],
         '18/stability_sha256')
    print('locked',len(table),'pairs',table.test.sum(),'test appearances')


def test():
    x=np.arange(32*3*27,dtype=float).reshape(32,3,27)
    y=np.repeat(np.arange(3),[5,10,17])
    i=subsample(y,18001)
    assert np.array_equal(i,subsample(y,18001)) and (np.diff(i)>0).all() and len(i)==30
    m,p,f=timed_pair(np.sin(x[i]/31),y[i],np.cos(x[:3]))
    m.update(index_hash=digest(i),seed=18001,version='demo',dataset=TARGETS[0])
    validate(m,p,f,i,TARGETS[0],18001,'demo')
    assert np.array_equal(decode(encode(f),3,m['fixed_hash']),f)
    print('Subsampling, fitting and serialization verified on synthetic data')


if __name__=='__main__':
    if sys.argv[1]=='test':
        test()
    elif sys.argv[1]=='worker':
        run_batch(sys.argv[2],int(sys.argv[3]))
    else:
        verify()
        if sys.argv[1]=='freeze':
            freeze()
        else:
            lane=int(sys.argv[1])
            assert lane in [0,1]
            for name in TARGETS:
                print('starting',name,lane,flush=True)
                guarded(__file__,name,lane)
