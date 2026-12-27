"""Subject-split follow-up, frozen MRS and pinned CPU PatchMTSC, with no scoring."""
import importlib.util
import sys
import time
import types
import numpy as np
from rehab_files18 import D,DIR,PIN,audit,load as source
from stability18 import CONTROL,guarded,timed_pair,encode
from repeat18 import check_model
from measure18 import store,load,warm,CACHE,save,digest
from score18 import rd
from lock18 import PHASE,verify
from sources import hashes

ROOT=CACHE/'rehab-predictions-18'


def library():
    # Load only the two public implementation files identified by immutable checksums.
    # Pin their names, so the wrapper's absolute import resolves to this same base.
    for key in ['multiverse','multiverse.classification']:
        pkg=types.ModuleType(key)
        pkg.__path__=[]
        sys.modules[key]=pkg
    for name in ['_torch_base','_patchmtsc']:
        pathname=DIR/(name+'.py')
        assert hashes(pathname)[0]==PIN[pathname.name]
        full='multiverse.classification.'+name
        spec=importlib.util.spec_from_file_location(full,pathname)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[full]=mod
        spec.loader.exec_module(mod)
    return mod.PatchMTSCClassifier


def setup():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return library()


def fit_patch(x,y,v):
    cls=setup()
    t=time.perf_counter()
    clf=cls(random_state=0,device='cpu')
    assert clf.n_epochs==100 and clf.validation_size==.2 and clf.batch_size==16
    clf.fit(x,y)
    assert len(clf.history_)==100
    assert np.isfinite([r['validation_loss'] for r in clf.history_]).all()
    p=np.asarray(clf.predict(v),dtype=np.int32)
    assert len(p)==len(v) and p.min()>=0 and p.max()<5
    return dict(pred_hash=digest(p),epoch=int(clf.best_epoch_),seed=0,code=PIN['_patchmtsc.py'],
                base=PIN['_torch_base.py'],seconds=time.perf_counter()-t),{'pred':p}


def original():
    q=rd('test_comparison').set_index('dataset').loc[D]
    assert q.mrs_pick==CONTROL
    records=rd('predictions')
    rows=records[records.dataset==D].sort_values('case')
    assert rows.case.tolist()==list(range(len(rows)))
    p=rows.mrs.to_numpy(np.int32)
    f=rows[CONTROL].to_numpy(np.int32)
    assert np.array_equal(p,f)
    return dict(recipe=CONTROL,pred_hash=digest(p),fixed_hash=digest(f)),dict(pred=p,fixed=f)


def inputs(f):
    x=source(f,'train','x').reshape(-1,16,161)
    y=np.char.lower(source(f,'train','y').astype(str).ravel())
    cls,ids=np.unique(y,return_inverse=True)
    v=source(f,'test','x').reshape(-1,16,161)
    assert len(cls)==5
    meta=rd('rehab_parts').query('fold==@f').set_index('part')
    labels=ids.astype(np.int64)
    assert digest(labels)==meta.loc['train','encoded_hash']
    assert digest(x)==meta.loc['train','input_hash'] and digest(v)==meta.loc['test','input_hash']
    return x,labels,v


def gate():
    verify()
    audit()
    check_model()
    a=rd('rehab_audit').iloc[0]
    assert bool(a.same_inputs_across_folds) and a.recordings==2432
    q=rd('rehab_parts').query('fold==0')
    assert len(q)==2
    return bool(q.matches_multiverse.eq(True).all() and q.labels_match.eq(True).all())


def path(f,arm):
    assert f in range(5) and arm in ('patch','mrs')
    ROOT.mkdir(exist_ok=True,parents=True)
    return ROOT/(arm+str(f)+'.npz')


def work(f,arm,reuse):
    x,y,v=inputs(f)
    if arm=='patch':
        m,q=fit_patch(x,y,v)
    elif reuse and f==0:
        m,q=original()
    else:
        warm('system',3)
        m,p,b=timed_pair(x,y,v)
        q=dict(pred=p,fixed=b)
    m.update(fold=f,arm=arm,train=len(x),test=len(v),input_hash=digest(x),
             training_hash=digest(y),query_hash=digest(v),version=check_model(),
             reuse=bool(arm=='mrs' and f==0 and reuse))
    store(path(f,arm),m,**q)
    print(f,arm,m.get('recipe','PatchMTSC'),m['reuse'],flush=True)


def run_lane(lane):
    # The two lanes use separate subprocesses capped at one thread each.
    assert lane in [0,1]
    reuse=gate()
    for f in range(5):
        if f%2!=lane:
            continue
        for arm in ['mrs','patch']:
            if path(f,arm).exists():
                continue
            print('begin',f,arm,flush=True)
            guarded(__file__,f,arm,int(reuse))


def freeze():
    reuse=gate()
    version=check_model()
    rows=[]
    for f in range(5):
        x,y,v=inputs(f)
        for arm in ['mrs','patch']:
            m,q=load(path(f,arm))
            assert m['fold']==f and m['version']==version and m['arm']==arm
            assert m['train']==len(x) and m['test']==len(v)
            assert m['input_hash']==digest(x) and m['query_hash']==digest(v) and m['training_hash']==digest(y)
            assert m['reuse']==(f==0 and arm=='mrs' and reuse)
            if arm=='patch':
                assert m['code']==PIN['_patchmtsc.py'] and m['base']==PIN['_torch_base.py']
                assert m['seed']==0 and 0<m['epoch']<=100
            else:
                assert digest(q['fixed'])==m['fixed_hash']
                if m['recipe']==CONTROL:
                    assert np.array_equal(q['pred'],q['fixed'])
                if m['reuse']:
                    assert np.array_equal(original()[1]['pred'],q['pred'])
            assert digest(q['pred'])==m['pred_hash']
            for pred in q.values():
                assert pred.shape==(len(v),) and pred.min()>=0 and pred.max()<5
            rows.append(dict(**m,**{k:encode(a) for k,a in q.items()}))
    z=save(rows,'18/rehab_predictions','%.14g')
    save([dict(file=s,sha256=hashes(PHASE/s)[0]) for s in
            ['rehab_predictions.csv','rehab_parts.csv','rehab_files.csv']],'18/rehab_sha256')
    print('Locked',len(z),'fits including reuse,',z.test.sum()//2,'distinct test cases')


def synthetic():
    c=setup()
    rng=np.random.default_rng(18054)
    x=rng.normal(size=(40,16,161))
    y=np.repeat(np.arange(5),8)
    # Apply the production geometry to two tiny batches, no archive records.
    t=time.perf_counter()
    clf=c(random_state=0,device='cpu',n_epochs=2).fit(x,y)
    assert len(clf.history_)==2 and clf.predict(x[:6]).shape==(6,)
    print('Synthetic PatchMTSC shape test OK',round(time.perf_counter()-t,2))


if __name__=='__main__':
    if sys.argv[1]=='worker':
        work(int(sys.argv[2]),sys.argv[3],bool(int(sys.argv[4])))
    elif sys.argv[1]=='test':
        synthetic()
    elif sys.argv[1]=='freeze':
        freeze()
    else:
        run_lane(int(sys.argv[1]))
