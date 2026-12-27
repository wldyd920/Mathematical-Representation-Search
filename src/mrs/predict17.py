"""Estimate unseen-source performance, then select, without any dataset name as feature."""
import json
import math
import sys
import time
import numpy as np
import pandas as pd
from tasks import RES,HERE,POOLS,origin,save,digest
from scale_tasks import sample,cached,DEVELOPMENT,DIR
from expand17 import restore
from circuits import Kernel,solve,mix,rbf
from forecast import Predictor,inputs,branches,aggregate,summaries,RECIPES,design,code,paper_code
from stats_mrs import contrast,cvfolds,interval

N=len(RECIPES)
B=RECIPES.index('wide')
OPS=np.stack([code(r) for r in RECIPES])
CHANNELS=['mean','paper','static','mixed','landmark','pilot','post','press']
OPS_PAPER=pd.read_csv(HERE/'literature_operators.csv').set_index('method')
LIT=pd.read_csv(RES/'13/literature.csv').set_index('dataset')
P_OPS=np.stack([paper_code(OPS_PAPER.loc[r,'attributes']) for r in LIT.columns[2:]])
EXCLUDE=set(map(origin,DEVELOPMENT)) & set(map(origin,POOLS['sealed']+POOLS['oracle']))
assert EXCLUDE=={'hand-bones','melbourne','shapes','worms'}


def train_grams(bank):
    return {k:Kernel(z.k,z.l[:0]) for k,z in bank.items()}


def one(d):
    x,Y,_,_,meta=sample(d)
    p=inputs(x,Y)
    yhash=digest(Y)
    saved={q:restore(d,q) for q in ['base','wide']}
    assert all(digest(a[2])==yhash for a in saved.values())
    saved={k:train_grams(v[0]) for k,v in saved.items()}
    post=[];times=[];check=[]
    for k in RECIPES:
        h=saved[k.split('_')[0]]
        start=time.perf_counter()
        if 'radial' in k:
            h={j:mix([z,rbf(z,z.k.diagonal(),np.array([]))]) for j,z in h.items()}
        g=aggregate(h,Y,k)
        u=solve(g.k,Y)
        times.append(time.perf_counter()-start)
        check.append(digest(u))
        post.append(summaries(g,Y).tolist())
    return dict(dataset=d,group=meta['group'],post=post,head_s=times,check=check,yhash=yhash,
                **{k:v.tolist() if hasattr(v,'tolist') else v for k,v in p.items()})


def collect():
    rows=[]
    for i,d in enumerate(DEVELOPMENT):
        p=cached('forecast',d,one)
        rows.append(p)
        print('data',i+1,d,p['rows'],flush=True)
    save([{k:p[k] for k in ['dataset','group','stat_s','pilot_s','rows','yhash']} for p in rows],
         '17/forecast_input_cost')
    out=[]
    for p in rows:
        for j,r in enumerate(RECIPES):
            out.append(dict(dataset=p['dataset'],group=p['group'],recipe=r,head_s=p['head_s'][j],
                            coef_hash=p['check'][j],**{a+str(i):v for a in ['raw','near','short','post','complexity']
                            for i,v in enumerate(p[a] if a in ('raw','near') else p[a][j])}))
    save(out,'17/forecast_descriptors','%.14g')
    return rows


def load_tables():
    f=pd.read_csv(RES/'17/forecast_descriptors.csv')
    ids=pd.MultiIndex.from_product([DEVELOPMENT,RECIPES],names=['dataset','recipe'])
    f=f.set_index(['dataset','recipe']).reindex(ids)
    assert not f.isna().any().any()
    timing=pd.read_csv(RES/'17/scale_timing.csv').set_index(['dataset','config','branch'])
    f['time']=f.head_s.to_numpy()+[timing.loc[(d,q.split('_')[0],'setup'),'fit_s']+
                      sum(timing.loc[(d,q.split('_')[0],k),'fit_s'] for k in branches(q)) for d,q in ids]
    a=pd.read_csv(RES/'17/scale.csv').rename(columns={'policy':'recipe'}).set_index(['dataset','recipe']).loc[ids]
    assert (a.group==f.group).all() and np.max(abs(100*a.correct/a.n-a.acc))<1.e-7
    tbl={k:f[[j for j in f.columns if j.startswith(k)]].to_numpy().reshape(-1,N,m)
         for k,m in zip(['raw','near','short','post','complexity'],[18,14,4,4,13])}
    tbl['y']=a.acc.to_numpy().reshape(-1,N)
    tbl['time']=f.time.to_numpy().reshape(-1,N)
    tbl['group']=f.group.to_numpy().reshape(-1,N)[:,0]
    assert len(set(tbl['group']))==88
    tbl['press']=tbl['post'][:,:,0]*100.
    tbl['dev']=np.array(DEVELOPMENT)
    for mode in ['static','landmark','pilot','post','paper']:
        tbl[mode]=np.stack([design(r[0],n[0],s,OPS if mode!='paper' else P_OPS,mode,p)
                      for r,n,s,p in zip(tbl['raw'],tbl['near'],tbl['short'],tbl['post'])])
    assert len(set(LIT.index)&set(DEVELOPMENT))==101
    assert all(LIT.loc[d,'group']==origin(d) for d in LIT.index)
    return tbl


def split(tbl,i,seed):
    groups=tbl['group']
    g=np.random.default_rng(1703+seed).permutation(np.unique(groups[i]))
    cal=np.isin(groups[i],g[:int(np.ceil(.2*len(g)))])
    return i[~cal],i[cal]


def weights(g):
    labels,count=np.unique(g,return_counts=True)
    return 1./(len(labels)*count[np.searchsorted(labels,g)])


def flat(X,Y,g):
    return X.reshape(-1,X.shape[-1]),Y.flatten(),np.repeat(weights(g)/Y.shape[1],Y.shape[1])


def train(tbl,proper):
    g=tbl['group'][proper]
    indices=np.array([i for i in proper if DEVELOPMENT[i] in LIT.index])
    y=LIT.loc[tbl['dev'][indices]].iloc[:,2:].to_numpy()
    assert set(LIT.loc[tbl['dev'][indices],'group'])<=set(g)
    paper=flat(tbl['paper'][indices],y,tbl['group'][indices])
    own=flat(tbl['static'][proper],tbl['y'][proper],g)
    md={'paper':Predictor.fit(*paper),'mean':weights(g)@tbl['y'][proper],
        'mixed':Predictor.fit(*[np.concatenate((u,v)) for u,v in zip(paper,own)])}
    for mode in ['static','landmark','pilot','post']:
        md[mode]=Predictor.fit(*flat(tbl[mode][proper],tbl['y'][proper],g))
    md['time']=Predictor.fit(*flat(tbl['complexity'][proper],np.log(tbl['time'][proper]),g),penalty=.01)
    return md


def predict(tbl,md,ix,mode):
    if mode=='mean':
        return np.tile(md['mean'],(len(ix),1))
    if mode=='press':
        return tbl['press'][ix]
    if mode=='time':
        return np.exp(md[mode].predict(tbl['complexity'][ix]))
    desc=mode if mode not in ['paper','mixed'] else 'static'
    return md[mode].predict(tbl[desc][ix]).clip(0,100)


def quantile(s,g):
    m=pd.Series(s).groupby(g).max()
    return float(np.sort(m.values)[math.ceil(.9*(1+len(m)))-1])


def calibration(tbl,md,cal,mode):
    pred=predict(tbl,md,cal,mode)
    obs=tbl['time' if mode=='time' else 'y'][cal]
    err=abs(np.log(pred/obs)) if mode=='time' else abs(pred-obs)
    chosen=err[np.arange(len(err)),pred.argmax(1)]
    return dict(picked=quantile(chosen,tbl['group'][cal]),all=quantile(err.max(1),tbl['group'][cal]))


def run(tbl):
    data=[];cost=[];info=[];folds=[]
    for i,train_cal,test in cvfolds(tbl['group']):
        train_ix,cal=split(tbl,train_cal,i)
        doc={'proper':train_ix,'calibrate':cal,'predict':test}
        assert sum(len(np.unique(tbl['group'][q])) for q in doc.values())==88
        for k,ix in doc.items():
            folds.extend(dict(fold=i,dataset=DEVELOPMENT[j],group=tbl['group'][j],role=k,
                         paper_train=int(k=='proper' and DEVELOPMENT[j] in LIT.index)) for j in ix)
        md=train(tbl,train_ix)
        for mode in CHANNELS+['time']:
            radii=calibration(tbl,md,cal,mode)
            info.append(dict(fold=i,mode=mode,n_calibration=len(set(tbl['group'][cal])),**radii))
            pred=predict(tbl,md,test,mode)
            for ix,j in enumerate(test):
                p=pred[ix]; a=tbl['y'][j]; b=tbl['time'][j]
                idx=p.argmax()
                record=dict(dataset=DEVELOPMENT[j],group=tbl['group'][j],fold=i,mode=mode)
                if mode=='time':
                    for r,sec,est in zip(RECIPES,b,p):
                        cost.append(dict(**record,recipe=r,measured=sec,estimated=est,logerr=abs(np.log(est/sec)),
                                     factor=max(est/sec,sec/est),covered=abs(np.log(est/sec))<=radii['all']))
                    continue
                for k,r in enumerate(RECIPES):
                    delta=radii['picked']
                    lo=max(0.,p[k]-delta);hi=min(100.,p[k]+delta)
                    data.append(dict(**record,recipe=r,chosen=int(k==idx),mae=abs(p[k]-a[k]),value=a[k],pred=p[k],
                        regret=a.max()-a[k],seconds=b[k],speed=b[B]/b[k],low=lo,high=hi,width=hi-lo,
                        hit=lo<=a[k]<=hi,hit_all=abs(p[k]-a[k])<=radii['all']))
    save(info,'17/forecast_radii')
    save(folds,'17/forecast_folds')
    save(cost,'17/forecast_cost')
    save(data,'17/forecast')
    # Final, deployable estimates. No shared-origin data even for calibration.
    ix=np.flatnonzero(~np.isin(tbl['group'],sorted(EXCLUDE)))
    proper,cal=split(tbl,ix,18)
    md=train(tbl,proper)
    out=dict(version=1,recipes=list(RECIPES),omitted=sorted(EXCLUDE),
           fit_sources=sorted(set(tbl['group'][proper])),cal_sources=sorted(set(tbl['group'][cal])),
           estimators={k:md[k].export() for k in md if k!='mean'},mean=md['mean'].tolist(),
           bands={k:calibration(tbl,md,cal,k) for k in CHANNELS+['time']})
    assert not set(out['fit_sources']) & set(out['cal_sources'])
    for mode,b in out['estimators'].items():
        q=Predictor.load(b)
        np.testing.assert_allclose(q.coef,md[mode].coef)
    (HERE/'estimates.json').write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n',
                                      encoding='utf-8',newline='\n')


def analyze():
    z=pd.read_csv(RES/'17/forecast.csv')
    j=pd.read_csv(RES/'17/forecast_cost.csv')
    out=[]; dif=[]
    keys=['dataset','group']
    def avg(g,col):
        return g.groupby('group')[col].mean().mean()
    m=z.groupby(keys+['mode']).mae.mean().unstack().reset_index()
    a=z[z.chosen==1].pivot(index=keys,columns='mode',values='value').reset_index()
    assert len(a)==150 and (z.groupby(keys+['mode']).chosen.sum()==1).all()
    wide=z[(z.recipe=='wide')&(z['mode']=='pilot')].set_index(keys)
    a['wide']=wide.value.loc[a.set_index(keys).index].values
    for mode in CHANNELS:
        h=z[z['mode']==mode]
        p=h[h.chosen==1]
        out.append(dict(mode=mode,mae=avg(h,'mae'),picked_mae=avg(p,'mae'),acc=avg(p,'value'),regret=avg(p,'regret'),
               delta=avg(p,'value')-a.groupby('group').wide.mean().mean(),speed=p.speed.median(),hit=p.hit.mean(),
               source_hit=p.groupby('group').hit.min().mean(),all_source_hit=h.groupby('group').hit_all.min().mean(),
               width=avg(p,'width'),distinct=p.recipe.nunique()))
        dif.append(dict(metric='accuracy',**contrast(a,mode,'wide')))
    for l,r in [('static','pilot'),('static','mixed'),('static','paper'),('static','landmark'),
                ('landmark','pilot'),('pilot','post'),('press','post'),('mean','static')]:
        dif.append(dict(metric='mae_reduction',**contrast(m,l,r)))
    print(save(out,'17/forecast_summary').round(3).to_string(index=False))
    print(save(dif,'17/forecast_contrasts')[['metric','left','right','group_mean','low','high']].round(3).to_string(index=False))
    print('absolute time factor, median p90, group coverage',j.factor.quantile([.5,.9]).values,
                j.groupby('group').covered.min().mean())


if __name__=='__main__':
    if 'analyze' not in sys.argv:
        if 'refit' not in sys.argv:
            collect()
        run(load_tables())
    analyze()
