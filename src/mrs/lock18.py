"""Verify every unscored official prediction against its fixed formula, then publish an audit trail."""
import json
import sys
import numpy as np
import pandas as pd
from measure18 import (ALL,ARM,REPEATS,RECIPES,DIR,HERE,RES,file,load,read,order,
                       result_file,signature,grid_meta,save,digest,origin)
from sources import hashes
from estimator import load_params

NAMES=[*ARM['system'],*ARM['reference']]
PHASE=RES/'18'
COMMIT=('commitments','predictions','inputs','initialization','estimates','code','exclusions')
PHASE.mkdir(exist_ok=True)


def inventory():
    rows=[]
    for i,d in enumerate(ALL):
        for arm in ARM:
            missing=[(m,r) for m,r in order(arm,i) if not result_file(d,m,r).exists()]
            if missing:
                rows.append((d,arm,len(missing),file(d,'stop-'+arm+'.json').exists()))
    print('pending arms',len(rows),'first missing',rows[:3])
    return rows


def lock(names):
    rows=[];scores=[];meta=[];grids=[];performance=[];issues=[]
    params=load_params()
    state=signature()
    for d in names:
        i=ALL.index(d)
        x,y,v,classes,overlap,info=read(d)
        assert origin(d) not in set(params['fit_sources']+params['cal_sources'])
        preds={'dataset':d,'case':np.arange(len(v)),'overlap':overlap.astype(int)}
        F=None
        for arm in ARM:
            prep,s=load(file(d,'input-'+arm+'.npz'))
            assert prep['input']==info and prep['sources']==state,(d,arm,'input changed')
            assert np.array_equal(s['classes'],classes) and np.array_equal(s['overlap'],overlap)
            performance.append(dict(dataset=d,arm=arm,input_s=prep['input_s'],**prep['preparation']))
            if arm=='system':
                F=prep['forecast']
                direct=grid_meta(x,y)
                for k in F:
                    np.testing.assert_allclose(F[k],direct[k],rtol=1.e-8,atol=1.e-7)
                for j,key in enumerate(RECIPES):
                    grids.append(dict(dataset=d,recipe=key,**{k:a[j] for k,a in F.items()}))
            stop=file(d,'stop-'+arm+'.json')
            omitted=set()
            if stop.exists():
                reason=json.loads(stop.read_text())
                issues.append(reason)
                assert arm=='reference'
                if len(x)>1536:
                    from routing import subset
                    ids=subset(y,1536,1704)
                    secondary=file(d,'stop-limited.json')
                    if secondary.exists():
                        record=json.loads(secondary.read_text())
                        assert record['dataset']==d and record['arm']=='reference' and record['limited']
                        assert record['reason'] in ['9GiB-worker','8GiB-system-reserve']
                        assert not result_file(d,'mrh',0,True).exists()
                        issues.append(record)
                    for m in ['mrs','mrh']:
                        src=result_file(d,m,0,True)
                        if not src.exists() and secondary.exists():
                            continue
                        q,p=load(src)
                        assert q['limited'] and q['hash']==digest(p['pred'])
                        assert q['dataset']==d and q['method']==m and q['fit']==len(ids)
                        assert q['xhash']==digest(x[ids]) and q['yhash']==digest(y[ids])
                        assert q['vhash']==info['vhash'] and p['pred'].shape==(len(v),)
                        preds[m+'_limited']=p['pred']
                        rows.append(q)
            for position,(m,r) in enumerate(order(arm,i)):
                src=result_file(d,m,r)
                if not src.exists():
                    assert stop.exists() and arm=='reference'
                    omitted.add(m)
                    continue
                q,p=load(src)
                assert not q['limited'] and q['sequence']==position and q['repetition']==r
                assert q['dataset']==d and q['method']==m and q['group']==origin(d)
                assert all(q[k]==info[k] for k in ['xhash','yhash','vhash','test','pool'])
                assert q['fit']==len(x) and q['hash']==digest(p['pred'])
                assert p['pred'].shape==(len(v),) and np.isin(p['pred'],np.unique(y)).all()
                if m in preds:
                    assert np.array_equal(preds[m],p['pred'])
                preds[m]=p['pred']
                if m=='mrs':
                    assert q['recipe']==RECIPES[np.argmax(F['pilot'])]
                    assert abs(q['estimate']-max(F['pilot']))<1.e-7
                elif m=='direct':
                    assert q['recipe']==RECIPES[np.argmax(F['pilot_hit'])]
                elif m!='mrh':
                    assert q['recipe']==m
                assert abs(q['total_s']-q['fit_s']-q['predict_s'])<1.e-7
                rows.append(q)
        for m,s in [('mrs','pilot'),('direct','pilot_hit')]:
            best=RECIPES[np.argmax(F[s])]
            assert np.array_equal(preds[m],preds[best]),(d,m,best)
        scores.append(pd.DataFrame(preds))
        meta.append(info)
        print(i+1,d,'verified',flush=True)
    if len(names)!=len(ALL):
        print('partial unscored check, no files written')
        return
    missing=pd.DataFrame(issues,columns=['dataset','arm','reason','peak_mib','limited'])
    save(missing,'18/exclusions')
    save(rows,'18/commitments','%.14g')
    save(pd.concat(scores,ignore_index=True),'18/predictions','%.15g')
    save(meta,'18/inputs')
    save(performance,'18/initialization')
    save(grids,'18/estimates','%.15g')
    save([dict(path='src/mrs/'+f,sha256=cal) for f,cal in (state|{x:hashes(HERE/x)[0] for x in
                                ['measure18.py','lock18.py','recover18.py','batch18.py','cohorts.json']}).items()],'18/code')
    save([dict(file=k+'.csv',sha256=hashes(PHASE/(k+'.csv'))[0]) for k in COMMIT],'18/sha256')
    verify()


def verify():
    manifest=pd.read_csv(PHASE/'sha256.csv')
    assert set(manifest.file)=={k+'.csv' for k in COMMIT}
    for row in manifest.itertuples():
        assert hashes(PHASE/row.file)[0]==row.sha256,row.file
    table=pd.read_csv(PHASE/'commitments.csv')
    data=pd.read_csv(PHASE/'predictions.csv')
    assert not table.duplicated(['dataset','method','repetition','limited']).any()
    assert not data.duplicated(['dataset','case']).any()
    assert set(data.dataset)==set(table.dataset)==set(ALL)
    for d,z in data.groupby('dataset',sort=False):
        assert np.array_equal(z.case,np.arange(len(z)))
        for r in table[table.dataset==d].itertuples():
            key=r.method+('_limited' if r.limited else '')
            assert digest(z[key].to_numpy(np.int32))==r.hash and len(z)==r.test
    print('verified',len(table),'measurements',len(data),'queries',len(ALL),'tasks')


if __name__=='__main__':
    if 'verify' in sys.argv:
        verify()
    elif 'status' in sys.argv:
        inventory()
    else:
        lock(sys.argv[1:] or ALL)
