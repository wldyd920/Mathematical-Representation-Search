"""Independent recomputation of reported quantities. No model fitting or weight updates."""
import sys
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from shared import OUT,WORK,save,table,shafile
from inference import contrast

checks=[]


def record(check,actual,target,tol=0):
    x,y=np.asarray(actual),np.asarray(target)
    assert x.shape==y.shape,(check,x.shape,y.shape)
    delta=float(np.max(abs(x.astype(float)-y.astype(float))))
    print(check,x.size,'max difference',round(delta,10))
    assert np.isfinite(delta) and delta<=tol,(check,delta,tol)
    checks.append(dict(test=check,values=x.size,maximum_error=delta,tolerance=tol))


def development():
    s=table('20/sources')
    assert not s.dataset.duplicated().any() and s.groupby('source').split.nunique().max()==1
    ss=s.groupby('source').representative.sum()
    record('one representative per source',ss,np.ones(88))
    benchmark={z:set(s[(s.representative==1)&(s.split==z)].dataset) for z in s.split.unique()}
    record('source counts',[len(benchmark[k]) for k in ['prior','feedback','transfer']],[50,18,20])
    c=table('20/cells')
    assert c.code.nunique()==len(c)==15625
    p=pd.read_csv(OUT/'21/predictions.csv.gz',float_precision='round_trip')
    combos=c.merge(p[['cell_id','fold']],on='cell_id',validate='one_to_one')
    record('one cell fold per path',combos.groupby('path_group').fold.nunique(),np.ones(4120))
    t=table('21/by_fold')
    j=t.groupby(['model','view'])[['tau','mae','regret']].mean()
    record('cell aggregates',j,table('21/summary').set_index(['model','view']).loc[j.index,j.columns],1.e-8)
    fits=table('22/measurements')
    assert len(fits)==5600 and set(fits.dataset)==benchmark['prior']
    record('measured validation accuracy',fits.hits/fits.n,fits.accuracy,1.e-10)
    assert fits.groupby('dataset').fold.nunique().max()==1
    assert fits.groupby('program').seen.nunique().max()==1
    r=table('22/refit')
    assert len(r)==40 and r.pred_hash_trial.eq(r.pred_hash_standalone).all()
    f=pd.read_csv(OUT/'22/forecasts.csv.gz')
    h=f.merge(fits[['dataset','program','accuracy','seen']],on=['dataset','program'],validate='many_to_one')
    assert len(h)==56000 and h.estimated.between(0,1).all()
    h['group']=np.where(h.seen.eq(1),'seen','new')
    h['err']=(h.estimated-h.accuracy).abs()
    idx=['model','group','dataset']
    u=h.groupby(idx)
    w=h.loc[u.score.idxmax()].set_index(idx).sort_index()
    v=table('22/paired').set_index(idx).sort_index()
    assert w.program.eq(v.selected).all()
    record('22 selected hits',100*w.accuracy,v.accuracy,1.e-5)
    record('22 missed accuracy',100*(u.accuracy.max()-w.accuracy),v.loss,1.5e-5)
    record('22 forecast errors',100*u.err.mean(),v.mae,1.5e-5)
    choices=table('23/choices')
    assert len(choices)==1050 and set(choices.dataset)==benchmark['prior']
    chosen=choices.merge(table('23/fits'),on=['dataset','program'],validate='many_to_one')
    a=chosen.assign(acc=100*chosen.hits/chosen.n).groupby(['dataset','method']).acc.mean()
    record('23 decisions',a,table('23/by_task').set_index(['dataset','method']).accuracy.loc[a.index],1.e-8)
    assert set(table('24/feedback').dataset)==benchmark['feedback']
    u=table('24/choices')
    assert set(u.dataset)==benchmark['transfer']
    v=u.merge(table('24/fits'),on=['dataset','program'],validate='many_to_one')
    assert len(v)==1920 and len(table('24/feedback'))==2160
    u=v.assign(y=100*v.hits/v.val_n).groupby(['arm','experience','dataset']).y.mean()
    record('24 recommendation scores',u,table('24/by_task').set_index(u.index.names).accuracy.loc[u.index],1.e-8)
    a=u.unstack('arm').loc[18]
    q=table('24/contrasts').query("experience==18 and effect=='D-A'").iloc[0]
    delta=contrast(a.D,a.A)
    record('24 primary paired interval',[delta[k] for k in ['mean','lo','hi']],[q[k] for k in ['mean','lo','hi']],1.e-8)
    r=table('24/replay')
    record('24 replay decisions and state fingerprints',[r.matched.sum(),r.generator_hash.sum(),
                    r.predictor_hash.sum(),r.archive_hash.sum()],[1920,96,96,96])


def diagnostics():
    seeds=table('21/seed_trials')
    join=seeds.merge(table('22/measurements'),on=['dataset','program','fold'],validate='many_to_one')
    assert len(join)==len(seeds)==6000 and not seeds.duplicated(['group','method','seed','dataset']).any()
    assert join.seen.eq(join.group.eq('seen').astype(int)).all()
    record('21 seed selections from actual counts',join.accuracy_x,100*join.hits/join.n,1.e-5)
    r=table('21/seed_summary')
    delta=[]
    for row in r.itertuples():
        a=join[join.group==row.group]
        scores=a.assign(measured=100*a.hits/a.n)
        key='measured' if row.metric=='accuracy' else row.metric
        s=scores.groupby(['seed','method'])[key].mean().unstack('method')
        delta.append((s['true']-s[row.control]).mean())
    record('21 seed matched effects',delta,r['mean'],1.e-5)
    grid=pd.read_csv(OUT/'24/grid.csv.gz')
    assert len(grid)==20480 and not grid.duplicated(['dataset','program']).any()
    raw=pd.read_csv(OUT/'21/series_pairs.csv.gz',float_precision='round_trip')
    assert len(raw)==34560
    scores=grid.set_index(['dataset','program']).hits
    counts=[scores.reindex(pd.MultiIndex.from_arrays([raw.dataset,raw[k]])).to_numpy() for k in ['left','right']]
    record('21 connection swap hits',counts[0]-counts[1],raw.hit_diff)
    rank=np.sign(raw.rank_gap).where(abs(raw.rank_gap)>1.e-6,0)
    credit=np.where(raw.hit_diff!=0,50+50*np.sign(raw.hit_diff)*rank,np.nan)
    p=raw.assign(check=credit).groupby(['arm','dataset']).check.mean()
    book=table('21/series_sources').query("group=='all' and method=='rank'").groupby(['arm','dataset']).accuracy.mean()
    record('21 connection swap accuracy',p,book,1.e-8)
    shared=grid.merge(table('24/fits'),on=['dataset','program'],validate='one_to_one')
    assert len(shared)==304
    record('24 grid prediction fingerprints',shared.pred_hash_x==shared.pred_hash_y,np.ones(len(shared)))
    m=table('24/match_matrix')
    assert len(m)==2400 and not m.duplicated(['arm','seed','dataset','donor']).any()
    same=m[m.dataset==m.donor].merge(table('24/crossed'),on=['arm','dataset','seed'],validate='one_to_one')
    assert len(same)==120
    record('24 original context',same.both,same['mean'],1.e-8)
    rows=[]
    targets=[]
    for row in table('24/match_summary').itertuples():
        a=m.pivot(index=['dataset','donor','seed'],columns='arm',values=row.metric)
        v=a.D-a.A if row.arm=='D-A' else a[row.arm]
        d,u=v.index.get_level_values(0),v.index.get_level_values(1)
        loo=[v[(d==u)&(d!=q)].mean()-v[(d!=u)&(d!=q)&(u!=q)].mean() for q in d.unique()]
        rows.append([v[d==u].mean(),v[d!=u].mean(),min(loo),max(loo)])
        targets.append([row.matched,row.other,row.loo_min,row.loo_max])
    record('24 matched summaries and source deletion ranges',rows,targets,1.e-8)


def cells():
    from cells20 import FILES
    src=WORK/'objectives_evaluations.npy'
    assert shafile(src)==FILES[src.name]
    orig=np.load(src,mmap_mode='r',allow_pickle=False)
    y=100*(1-orig[:,:,:,199,0].astype(float).mean(axis=2)).T
    tasks=['cifar10','cifar100','ImageNet16-120']
    first=pd.read_csv(OUT/'21/predictions.csv.gz',float_precision='round_trip')
    extra=pd.read_csv(OUT/'21/knn_predictions.csv.gz',float_precision='round_trip')
    assert first.cell_id.equals(extra.cell_id) and first.fold.equals(extra.fold)
    assert first.cell_id.equals(table('20/cells').cell_id)
    for label,p,df in [('21',first,table('21/by_fold').query("view=='all'")),
                       ('knn',extra,table('21/knn_folds'))]:
        rows=[]
        for row in df.itertuples():
            mask=p.fold.to_numpy()==row.fold
            actual=y[mask,tasks.index(row.task)]
            score=p[row.model+'_'+row.task].to_numpy()[mask]
            key=row.model+('_cal_' if label=='21' else '_')+row.task
            observed=p[key].to_numpy()[mask]
            rows.append([kendalltau(score,actual).statistic,abs(observed-actual).mean(),
                         actual.max()-actual[score.argmax()]])
        for j,metric in enumerate(['tau','mae','regret']):
            record(label+' upstream '+metric,np.asarray(rows)[:,j],df[metric],2.e-8)


def final():
    from verify25 import all_locked,read_frozen
    from panel25 import PANEL
    all_locked()
    repeats=table('25/stability_outputs')
    groups=repeats.groupby(['dataset','arm'])
    assert len(groups)==27 and len(repeats)==27*1024
    record('25 proposal draw counts',groups.selected.sum(),np.full(27,512))
    v=table('25/stability_tasks')
    close=v.merge(repeats,left_on=['dataset','arm','frozen'],right_on=['dataset','arm','program'],validate='one_to_one')
    assert len(close)==27
    record('25 frozen choice recurrence',close.frozen_repeat,close.selected/512,1.e-10)
    rep=table('25/refit')
    assert rep.dataset.tolist()==PANEL
    record('25 deployed program order',rep.ordered_matches,np.full(9,16))
    record('25 deployed predictions',rep.agreement,rep.test)
    m=table('25/metrics')
    assert len(m)==9*9+1
    f=table('25/by_class')
    check=f.groupby(['dataset','method'])[['test','hits']].sum()
    idx=m.set_index(['dataset','method']).sort_index()
    record('25 class counts',check,idx[['n','hits']])
    record('25 accuracy',100*idx.hits/idx.n,idx.accuracy,1.e-8)
    b=f.assign(rate=100*f.hits/f.test).groupby(['dataset','method']).rate.mean()
    record('25 balanced accuracy',b,idx.balanced,1.e-8)
    second=table('25/rescore').set_index(['dataset','method']).sort_index()
    record('25 independent decoder scores',second[['hits','accuracy','balanced']],idx[['hits','accuracy','balanced']],1.e-8)
    score=table('25/reference_scores')
    comp=table('25/comparison')
    for d in PANEL:
        pred,sel,res=read_frozen(d)
        row=rep.loc[rep.dataset==d].iloc[0]
        assert row.program==sel[sel.method=='D'].program.item()
        assert row.test==len(pred) and row.prediction_sha256==hashlib.sha256(pred.D.to_numpy(dtype='<i8').tobytes()).hexdigest()
        for a in table('25/agreements').query('dataset==@d').itertuples():
            assert a.differences==(pred.D!=pred[a.method]).sum()
            assert a.only_D-a.only_other==idx.loc[(d,'D'),'hits']-idx.loc[(d,a.method),'hits']
        top=pd.to_numeric(score[(score.dataset==d)&(score.compatible==True)].accuracy)
        if len(top):
            found=comp[comp.dataset==d].iloc[0]
            record('25 difference '+d,idx.loc[(d,'D'),'accuracy']-top.max(),found.delta_pp,1.e-8)
    t=m[(m.auxiliary==0)&(m.method!='D_full')].groupby('method').accuracy.mean()
    record('25 eight-task aggregation',t,table('25/summary').set_index('method').accuracy.loc[t.index],1.e-8)


if __name__=='__main__':
    development()
    if '--cells' in sys.argv:
        cells()
    if '--final' in sys.argv:
        diagnostics()
        final()
    if '--save' in sys.argv:
        assert '--final' in sys.argv and '--cells' in sys.argv
        save('audit',checks)
