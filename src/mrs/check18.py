"""Independent recount from the raw text archive and the public case-by-case commitment.

No feature transforms, training code, scorer functions or statistics helpers are used.
All inputs other than original archive files are in the repository.
"""
from pathlib import Path
from math import comb
import hashlib
import os
import tempfile
import statistics
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=Path(os.environ.get('MRS_DATA',Path(tempfile.gettempdir())/'mrs-12-18'))
RESULT=ROOT/'results/12-18'
OUT=RESULT/'18'
CONTROLS=('direct','wide','wide_radial_C','mrh')
CANDIDATES=('base_R','base_RH','base','wide_R','wide_RH','wide','wide_C','wide_radial_C')


def csv(k):
    return pd.read_csv(OUT/(k+'.csv'))


def near(x,y,tol=1.e-6):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol,equal_nan=True)


def signed(a):
    x=sum(int(v>1.e-9) for v in a)
    y=sum(int(v<-1.e-9) for v in a)
    n=x+y
    p=min(1.,2*sum(comb(n,j) for j in range(min(x,y)+1))/2**n)
    return x,y,p


def read(f,hashes):
    sha=hashlib.sha256()
    start=False
    text=[]
    with (DATA/f).open('rb') as data:
        for raw in data:
            sha.update(raw)
            line=raw.strip()
            if not line or line.startswith(b'#'):
                continue
            if start:
                text.append(line.split(b':')[-1].decode('latin1').strip().lower())
            elif line.lower().startswith(b'@data'):
                start=True
    assert sha.hexdigest()==hashes[f] and text,f
    return text


def checkfiles():
    for name in ('sha256','batch_sha256'):
        for a in csv(name).itertuples():
            raw=(OUT/a.file).read_bytes().replace(b'\r\n',b'\n')
            assert hashlib.sha256(raw).hexdigest()==a.sha256,a.file
    for item in csv('code').itertuples():
        b=(ROOT/item.path).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(b).hexdigest()==item.sha256,item.path


def decisions(tasks):
    tags=['mean','paper','static','mixed','landmark','pilot','pilot_hit']
    errors=csv('forecasts_by_task').set_index(['dataset','method'])
    estimates=csv('estimates')
    summary=csv('forecast_summary').query('scope=="sealed"').set_index('method')
    by={k:[] for k in tags}
    for d,task in tasks.items():
        scores=np.asarray([task[m]['acc'] for m in CANDIDATES])
        grid=estimates[estimates.dataset==d].set_index('recipe').loc[list(CANDIDATES)]
        for k in tags:
            e=grid[k].values
            first=np.argmax(e)
            z=errors.loc[(d,k)]
            assert z.picked==CANDIDATES[first]
            mae=np.mean(np.abs(scores-e))
            va=abs(scores[first]-e[first])
            regret=max(scores)-scores[first]
            centered=np.mean(abs(scores-scores.mean()-(e-e.mean())))
            vals=[mae,centered,va,regret,scores[first]]
            cols=['mae','centered_mae','picked_mae','regret','accuracy']
            near(vals,z[cols].to_numpy(float))
            if k=='pilot':
                assert task['mrs']['recipe']==z.picked
                near(task['mrs']['acc'],scores[first])
            if k=='pilot_hit':
                assert task['direct']['recipe']==z.picked
                near(task['direct']['acc'],scores[first])
            if task['mrs']['pool']=='sealed':
                by[k].append(vals)
    for method,t in by.items():
        near(np.mean(t,axis=0),summary.loc[method,cols].to_numpy(float))


def independent():
    checkfiles()
    manifest=pd.concat([pd.read_csv(RESULT/(k+'_files.csv')) for k in ('sealed','oracle')])
    hashes=manifest.set_index('file').sha256.to_dict()
    x=csv('inputs')
    assert len(x)==32 and x.dataset.nunique()==32
    p=csv('predictions')
    table=csv('test_metrics').set_index(['dataset','method'])
    q=csv('test_comparison').set_index('dataset')
    audit=csv('discordance').set_index(['dataset','other'])
    runs=csv('commitments')
    assert table.index.is_unique and q.index.is_unique
    tasks={}
    for row in x.itertuples():
        d=row.dataset
        lab=sorted(set(read(d+'_TRAIN.ts',hashes)))
        test=read(d+'_TEST.ts',hashes)
        assert len(lab)==row.classes and len(test)==row.test
        assert set(test)<=set(lab)
        index={k:i for i,k in enumerate(lab)}
        t=np.array([index[k] for k in test])
        data=p[p.dataset==d].sort_values('case')
        assert np.array_equal(np.arange(len(test)),data.case.values)
        no_overlap=data.overlap.to_numpy()==0
        track=runs[runs.dataset==d]
        jobs={}
        for (name,limit),rows in track.groupby(['method','limited']):
            key=name+('_limited' if limit else '')
            actual=data[key].to_numpy(dtype=np.int32)
            assert all(data[key]==actual)
            sha=hashlib.sha256(str((actual.shape,actual.dtype.str)).encode()+actual.tobytes()).hexdigest()
            assert rows.hash.unique().tolist()==[sha]
            hit=actual==t
            correct=int(np.count_nonzero(hit))
            val=100.*correct/len(test)
            cm=np.zeros((len(lab),len(lab)),int)
            np.add.at(cm,(t,actual),1)
            count=cm.sum(axis=1)
            mask=count!=0
            balanced=100*np.mean(cm.diagonal()[mask]/count[mask])
            time=statistics.median(list(rows.fit_s+rows.predict_s))
            a=table.loc[(d,key)]
            assert correct==a.correct and len(rows)==a.repetitions
            assert a.test==row.test and rows.recipe.nunique()==1 and rows.recipe.iloc[0]==a.recipe
            assert np.sum(hit&no_overlap)==a.clean_correct and no_overlap.sum()==a.clean_n
            near([val,balanced,time],[a.accuracy,a.balanced,a.seconds])
            near([val,balanced,time],[q.loc[d,key],q.loc[d,key+'_balanced'],q.loc[d,key+'_s']])
            jobs[key]=dict(pool=row.pool,group=row.group,acc=val,recipe=a.recipe,sec=time,hit=hit)
        for key in ('mrs','direct'):
            assert np.array_equal(data[key],data[jobs[key]['recipe']])
        for b in CONTROLS:
            if b not in jobs:
                continue
            j=jobs['mrs']['hit'].astype(int)-jobs[b]['hit'].astype(int)
            w,l,pval=signed(j)
            a=audit.loc[(d,b)]
            assert w==a.mrs_only and l==a.other_only
            near([pval,100*j.mean()],[a.exact_p,a.difference])
        tasks[d]=jobs
        print(d,'audited',len(jobs),len(test),flush=True)
    assert len(table)==sum(map(len,tasks.values()))
    decisions(tasks)
    return tasks,len(p),len(runs)


def verify(tasks):
    c=csv('contrasts').query('scope=="sealed" and metric=="accuracy"').set_index('other')
    time=csv('cost').query('scope=="sealed"').set_index('other')
    summary=csv('summary').query('scope=="sealed"').set_index('method')
    primary=[x for x in tasks.values() if x['mrs']['pool']=='sealed']
    assert len(primary)==len(set(x['mrs']['group'] for x in primary))==30
    ps=[]
    for k in CONTROLS:
        z=[x for x in primary if k in x]
        delta=[x['mrs']['acc']-x[k]['acc'] for x in sorted(z,key=lambda m:m['mrs']['group'])]
        win,loss,p=signed(delta)
        ps.append((p,k))
        idx=np.random.default_rng(1209).integers(len(z),size=(10000,len(z)))
        ci=np.percentile(np.array(delta)[idx].mean(axis=1),[2.5,97.5])
        a=c.loc[k]
        assert a.groups==len(z) and a.group_wins==win and a.group_losses==loss
        near([statistics.mean(delta),*ci,p],[a.group_mean,a.low,a.high,a.sign_p])
        r=np.array([x[k]['sec']/x['mrs']['sec'] for x in z])
        ratio=statistics.median(r)
        speed=np.percentile(np.median(r[idx],axis=1),[2.5,97.5])
        b=time.loc[k]
        near([ratio,*speed],[b['median'],b.low,b.high])
        assert bool(b.pass_speed)==(ci[0]>-.5 and ratio>=1.5 and speed[0]>1)
        near(np.mean([x[k]['acc'] for x in z]),summary.loc[k,'avg'])
    adjusted=0
    for i,(p,k) in enumerate(sorted(ps)):
        adjusted=max(adjusted,min(1,p*(len(ps)-i)))
        near(adjusted,c.loc[k,'holm'])
    near(np.mean([x['mrs']['acc'] for x in primary]),summary.loc['mrs','avg'])


if __name__=='__main__':
    data,n,m=independent()
    verify(data)
    print('OK:',len(data),'tasks',n,'case rows',m,'measurements, forecasts, confidence intervals, decisions')
