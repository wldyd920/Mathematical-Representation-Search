"""Fixed-budget channel and time control experiments using original development TRAIN only."""
import json
import time
import numpy as np
import pandas as pd
from tasks import DEVELOPMENT,inputs,raw,new,training_loaders,normalize_shape,RES,digest,save,POOLS,labels
from scale_tasks import indices,cached,DIR
from resolution import selection,rotate,compress
from expand17 import fit_bank,restore
from forecast import aggregate,WIDE
from circuits import mix
from signals import line,safe
from stats_mrs import contrast,holm


def unlimited(d):
    assert d in DEVELOPMENT
    if d in POOLS['extra'] or d in POOLS['reserve']:
        x,y,_=new(d,nchan=1000000,width=1000000)
    elif d in inputs.TASKS or d in inputs.L:
        x,y,_=raw(d,'TRAIN','sources' if d in inputs.TASKS else 'l_sources')
    else:
        x,y=training_loaders()[d]()
    return safe(x[:,None,:] if x.ndim==2 else x),np.asarray(y)


def run(d):
    rawx,rawy=unlimited(d)
    n,c,t=rawx.shape
    results=[]
    extra=dict(dataset=d,original_c=c,original_t=t)
    if t<=1024 and c<=24:
        return dict(records=results,info=extra)
    x=normalize_shape(rawx)
    i,j,_=indices(x,rawy)
    bank,_,y,truth=restore(d)
    assert np.array_equal(labels(rawy[i]),y)
    assert np.array_equal(np.searchsorted(np.unique(rawy[i]),rawy[j]),truth)
    ref=aggregate(bank,y,'wide')
    src=json.loads((DIR/'extended'/f'{d}.json').read_text())
    check=src['meta']
    assert digest(x[i])==check['xhash'] and digest(x[j])==check['vhash']
    def item(mode,name,g,seconds=0.,ch=''):
        p=g.predict(y).argmax(1)
        if name=='even':
            assert digest(p)==next(r for r in src['records'] if r['policy']=='wide')['hash']
        hits=int((p==truth).sum())
        results.append(dict(**extra,group=check['group'],mode=mode,name=name,fit=len(i),test=len(j),
                correct=hits,acc=100*hits/len(j),hash=digest(p),indices=ch,secs=seconds))
    def evaluate(mode,name,a,b,start,ids=''):
        g=aggregate(fit_bank(a,b,WIDE)[0],y,'wide')
        dt=time.perf_counter()-start
        item(mode,name,g,dt,ids)
        item(mode,name+'_mix',mix([ref,g]),dt,ids)
    if c>24:
        original=normalize_shape(rawx,nchan=c)
        a,b=original[i],original[j]
        item('channel','even',ref)
        for name in ['score','diverse','random','sign','pca']:
            start=time.perf_counter()
            if name in ['sign','pca']:
                A,B=rotate(a,b,name)
                evaluate('channel',name,A,B,start)
            else:
                ids=selection(a,y,name)
                assert len(np.unique(ids))==24
                evaluate('channel',name,safe(a[:,ids]),safe(b[:,ids]),start,'|'.join(map(str,ids)))
    if t>1024:
        original=normalize_shape(rawx,width=t)
        a,b=original[i],original[j]
        item('length','even',ref)
        for name in ['mean','point','pair']:
            start=time.perf_counter()
            evaluate('length',name,compress(a,name),compress(b,name),start)
    return dict(records=results,info=extra)


def summary(records):
    z=save([r for s in records for r in s['records']],'17/resolution')
    save([s['info'] for s in records],'17/resolution_sources')
    results=[];means=[]
    for mode,g in z.groupby('mode'):
        q=g.pivot(index=['dataset','group'],columns='name',values='acc').reset_index()
        assert not q.isna().any().any()
        for name in q.columns[2:]:
            means.append(dict(mode=mode,name=name,n=len(q),groups=q.group.nunique(),
                     accuracy=q.groupby('group')[name].mean().mean()))
            if name!='even':
                results.append(dict(mode=mode,**contrast(q,name,'even')))
    main=[r for r in results if r['left'] in ['diverse','mean']]
    assert len(main)==2
    for r,p in zip(main,holm([a['sign_p'] for a in main])):
        r.update(holm=p,passed=p<.05 and r['low']>0 and r['group_mean']>=.5 and r['groups']>=8)
    print(save(means,'17/resolution_summary').round(3).to_string(index=False))
    print(save(results,'17/resolution_contrasts')[['mode','left','group_mean','low','high','holm']].round(3).to_string(index=False))


if __name__=='__main__':
    rows=[]
    for k,d in enumerate(DEVELOPMENT):
        p=cached('shape',d,run)
        rows.append(p)
        if p['records']:
            print('shape',k+1,d,flush=True)
    summary(rows)
