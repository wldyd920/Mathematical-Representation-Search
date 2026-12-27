"""Fixed storage check for all tasks with more than 1,536 training cases; no query labels."""
from unittest.mock import patch
from pathlib import Path
import sys
import json
import subprocess
import time
import psutil
import numpy as np
import pandas as pd
import storage18 as base
from measure18 import file,load,store,hashes,digest,save,HERE,RES,ALL,result_file
from batch18 import target as batched

INITIAL=base.compact_fit
OUT=RES/'18'
BLOCK=1024
ROWS=128


def in_blocks(clf,X,y):
    """Call the same reductions separately for independent columns and rows."""
    from sklearn.linear_model import _base,_ridge
    counters=[0,0]
    class Columns:
        def __getattr__(self,key):
            return getattr(np,key)

        def average(self,a,axis=None,weights=None,**kw):
            if axis!=0 or a.ndim!=2 or not np.shares_memory(a,X):
                return np.average(a,axis=axis,weights=weights,**kw)
            assert weights.ndim==1 and len(weights)==len(a) and not kw
            parts=[]
            for j in range(0,a.shape[1],BLOCK):
                parts.append(np.average(a[:,j:j+BLOCK],axis=0,weights=weights))
            counters[0]+=1
            return np.concatenate(parts)

    diag=_ridge._RidgeGCV._decomp_diag
    def rows(weights,Q):
        counters[1]+=1
        return np.concatenate([diag(weights,Q[i:i+ROWS]) for i in range(0,len(Q),ROWS)])

    with patch.object(_base,'np',Columns()),patch.object(_ridge._RidgeGCV,'_decomp_diag',staticmethod(rows)):
        model=INITIAL(clf,X,y)
    assert counters==[1,len(clf.alphas)],counters
    return model


def tests():
    from sklearn.linear_model import RidgeClassifierCV
    base.version()
    rng=np.random.default_rng(1810)
    rows=[]
    for n,p in [(128,1024),(131,1373),(258,2063)]:
        for c in (2,5):
            for factor in (0.,1.):
                y=np.arange(n)%c
                x=(rng.normal(size=(n,p))+factor*rng.normal(size=(c,p))[y]).astype(np.float32)
                x[:,:3]=1
                v=rng.normal(size=(57,p)).astype(np.float32)
                def estimator():
                    return RidgeClassifierCV(alphas=np.logspace(-3,3,10))
                original=estimator().fit(x,y)
                small=in_blocks(estimator(),x.astype(np.float64),y)
                pred=original.predict(v)
                assert np.array_equal(pred,small.predict(v)) and original.alpha_==small.alpha_
                row=dict(train=n,test=len(v),features=p,classes=c,signal=factor,alpha=small.alpha_,matches=len(v))
                for k in ['coef_','intercept_','best_score_','decision_function']:
                    a=getattr(original,k); b=getattr(small,k)
                    if callable(a):
                        a=a(v);b=b(v)
                    np.testing.assert_allclose(a,b,atol=1.e-8,rtol=1.e-8)
                    row[k.rstrip('_')+'_max_error']=np.max(abs(np.asarray(a)-np.asarray(b)))
                rows.append(row)
    results=save(rows,'18/block_checks','%.14g')
    print('tested',len(results),'cases',results.matches.sum(),'alphas',results.alpha.unique())
    print(results.filter(regex='_max_error').max())


def plan():
    names=[]
    for d in ALL:
        a=load(file(d,'input-system.npz'))[0]['input']
        if a['train']>1536:
            names.append(d)
    assert len(names)==12
    return names


def result(d):
    return file(d,'blocks-mrh.npz')


def stopped(d):
    return file(d,'blocks-stop.json')


def progress(d,step):
    file(d,'blocks-state.txt').write_text(step)


def worker(d):
    assert d in plan()
    with patch.object(base,'compact_fit',in_blocks),patch.object(base,'progress',progress),patch.object(base,'target',result):
        base.worker(d)


def guard(d):
    if result(d).exists() or stopped(d).exists():
        return
    progress(d,'startup')
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    tic=time.perf_counter()
    p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'worker',d],creationflags=flags)
    h=psutil.Process(p.pid)
    reason=None;peak=0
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
        msg=dict(dataset=d,reason=reason,step=file(d,'blocks-state.txt').read_text(),
                 peak_mib=peak/2**20,elapsed_s=time.perf_counter()-tic)
        stopped(d).write_text(json.dumps(msg))
        print(msg,flush=True)
    elif code:
        raise RuntimeError((d,code))
    else:
        row=load(result(d))[0]
        print('completed',d,round(row['total_s'],2),round(row['sampled_mib']),flush=True)


def freeze():
    summary=[];pred=[]
    for d in plan():
        if stopped(d).exists():
            assert not result(d).exists()
            summary.append(json.loads(stopped(d).read_text()))
            continue
        rec,t=load(result(d))
        p=t['pred']
        info=load(file(d,'input-system.npz'))[0]['input']
        assert rec['script']==hashes(HERE/'storage18.py')[0]
        assert all(rec[k]==info[k] for k in ['train','test','xhash','vhash','yhash','dataset','group'])
        assert p.shape==(info['test'],) and p.min()>=0 and p.max()<info['classes']
        assert digest(p)==rec['hash']
        for name,f in [('storage',base.target(d)),('batch',batched(d)),('original',result_file(d,'mrh',0))]:
            if f.exists():
                a,b=load(f)
                rec[name+'_matches']=int((p==b['pred']).sum())
                rec[name+'_same_alpha']=a['alpha']==rec['alpha']
        summary.append(rec)
        pred.append(pd.DataFrame(dict(dataset=d,case=np.arange(len(p)),mrh_blocks=p)))
    log=save(summary,'18/block_log','%.14g')
    save(pd.concat(pred,ignore_index=True),'18/block_predictions')
    files=[dict(file=k,sha256=hashes(OUT/k)[0]) for k in ('block_log.csv','block_predictions.csv','block_checks.csv')]
    files.append(dict(file='src/mrs/block18.py',sha256=hashes(HERE/'block18.py')[0]))
    save(files,'18/block_sha256')
    print(log[['dataset','step','test','storage_matches','storage_same_alpha']].to_string(index=False))


if __name__=='__main__':
    if 'worker' in sys.argv:
        worker(sys.argv[2])
    elif 'test' in sys.argv:
        tests()
    else:
        assert (OUT/'block_checks.csv').exists()
        for d in plan():
            guard(d)
        freeze()
