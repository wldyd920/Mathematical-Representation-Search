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


def supplementary():
    """Rebuild public comparisons, source-level tests and nested TRAIN selections."""
    from scipy.stats import binomtest
    main=table('25/metrics')
    m=main[(main.auxiliary==0)&(main.method!='D_full')].copy()
    c=table('25/costs')
    record('25 total seconds',c[['design','inner_small_fit','fit','predict']].sum(axis=1),c.summed_component_seconds,1.e-7)
    z=m[m.method.isin(['A','D','uniform'])]
    record('25 extrapolation errors',abs(z.accuracy-z.predicted_small.astype(float)),z.expanded_abs_error,1.e-8)
    r=table('25/reference_scores')
    pp=r[r.compatible.eq(True)].copy()
    assert not pp.duplicated(['dataset','method']).any()
    aa=m[m.method=='D'].set_index('dataset').accuracy
    values=[]
    target=[]
    for row in table('25/head_to_head').itertuples():
        b=pp[pp.method==row.method].set_index('dataset').accuracy.astype(float)
        v=b.index.intersection(aa.index)
        assert sorted(v)==sorted(row.datasets.split('|'))
        diff=aa[v]-b[v]
        values.append([len(v),b[v].mean(),aa[v].mean(),diff.mean(),(diff>1.e-8).sum(),
                       (abs(diff)<=1.e-8).sum(),(diff< -1.e-8).sum()])
        target.append([row.n,row.reported,row.D,row.delta_pp,row.wins,row.ties,row.losses])
    record('25 matched public aggregates',values,target,1.e-8)
    peers=table('25/peer_check')
    assert len(peers)==24 and not peers.original_order_match.any()
    record('25 external resampled scores',100*peers.hits/peers.test,peers.published,1.e-8)
    f=table('25/forecaster_results')
    record('25 external reported maxima',100*f.top_hits/f.n_test,f.maximum,1.e-8)
    def tests(tag,a,s):
        entries=[]
        expected=[]
        ps=[]
        for row in s.itertuples():
            b=a.pivot(index=tag,columns='method',values=row.metric)
            d=(b[row.left]-b[row.right]).to_numpy()
            pos=int((d>1.e-8).sum())
            neg=int((d< -1.e-8).sum())
            p=binomtest(pos,pos+neg).pvalue if pos+neg else 1.
            ps.append(p)
            loo=(d.sum()-d)/(len(d)-1)
            entries.append([len(d),d.mean(),pos,len(d)-pos-neg,neg,p,loo.min(),loo.max()])
            expected.append([row.n,row.mean,row.wins,row.ties,row.losses,row.sign_p,
                        getattr(row,'minimum',getattr(row,'leave_one_min',None)),
                        getattr(row,'maximum',getattr(row,'leave_one_max',None))])
        record('25 signed comparisons by '+tag,entries,expected,1.e-8)
        idx=np.argsort(ps)
        fixed=np.minimum(1.,np.maximum.accumulate(np.asarray(ps)[idx]*np.arange(len(ps),0,-1)))
        record('25 Holm by '+tag,fixed,s.holm.to_numpy()[idx],1.e-8)
    tests('dataset',m,table('25/sensitivity'))
    cd='25/crowd/'
    gd='25/groups/'
    who=table(cd+'test_by_person')
    t=who.groupby('method')[['hits','n']].sum().sort_index()
    frozen=m.query("dataset=='CrowdSourced'").set_index('method').sort_index()
    record('25 official EEG participants',t,frozen[['hits','n']])
    record('25 EEG remove-one rates',100*(who.method.map(t.hits)-who.hits)/(who.method.map(t.n)-who.n),who.without,1.e-8)
    a=table(cd+'scores')
    assert len(a)==140 and not a.duplicated(['fold','method']).any()
    record('25 EEG performance',100*a.hits/a.n,a.accuracy,1.e-8)
    record('25 EEG participants mean',a.groupby('method')[['accuracy','balanced']].mean(),
           table(cd+'summary').set_index('method').sort_index()[['accuracy','balanced']],1.e-8)
    tests('fold',a,table(cd+'tests'))
    ids=table(gd+'ids')
    record('25 held-out shared IDs',ids[ids.shared_groups!=''].shared_groups,np.zeros(4))
    aa=table(gd+'people_scores')
    assert len(aa)==60 and not aa.duplicated(['fold','method']).any()
    record('25 grouped performance',100*aa.hits/aa.n,aa.accuracy,1.e-8)
    v=aa.merge(a,on=['fold','method'],validate='one_to_one')
    record('25 grouped unchanged reference',v[['original','original_balanced']],v[['accuracy_y','balanced_y']])
    cols=['accuracy','balanced','original','original_balanced']
    record('25 grouped means',aa.groupby('method')[cols].mean(),table(gd+'people_summary').set_index('method').sort_index()[cols],1.e-8)
    conf=table(cd+'confusion')
    assert len(conf)==200 and not conf.duplicated(['validation','fold','method']).any()
    for label,sheet in [('row',a),('group',aa)]:
        part=conf[conf.validation==label].merge(sheet,on=['fold','method'],validate='one_to_one')
        assert len(part)==len(sheet)
        hits=part.n00+part.n11
        record('25 '+label+' confusion counts',hits,part.hits)
        record('25 '+label+' confusion total',hits+part.n01+part.n10,part.n)
        rate=50*(part.n00/(part.n00+part.n01)+part.n11/(part.n10+part.n11))
        record('25 '+label+' balanced rates',rate,part.balanced,1.e-8)
        if label=='row':
            assert part.prediction_sha_x.eq(part.prediction_sha_y).all()
    fits=table(cd+'choices')
    costs=table(cd+'resources')
    keys=costs.set_index(['fold','program']).prediction_sha
    assert keys.index.is_unique
    for row in a[a.program!='vote'].itertuples():
        assert row.prediction_sha==keys.loc[row.fold,row.program]
    w=table(gd+'people_weights')
    for prefix,n in [('',5),('people_',10)]:
        split=table(gd+prefix+'splits')
        assert len(split)==3*n and len(split.panel.unique())==n
        record('25 '+prefix+'split integrity',split[['new_shared','ntrain','nval','missing_train','missing_val','unseen']],
               np.tile([0,512,256,0,0,0],(len(split),1)))
        inner=table(gd+prefix+'inner')
        assert inner.groupby(['panel','program']).size().eq(3).all() and inner.n.eq(256).all()
        rates=inner.assign(value=inner.hits/inner.n).groupby(['panel','program']).value.mean()
        checks0=[]
        checks1=[]
        for k,lines in table(gd+prefix+'impact').groupby('panel'):
            if prefix:
                base=fits[fits.fold==k].copy()
                updated=w[w.fold==k]
            else:
                base=table('25/'+k+'/selection')
                log=table('25/'+k+'/inner')
                base['inner']=base.program.map(log.assign(value=log.hits/log.n).groupby('program').value.mean())
            for row in lines.itertuples():
                votes=base[base.method==row.arm+'_vote']
                progs=votes.program.tolist()
                assert len(progs)==4 and progs[0]==row.first
                old=votes.inner.to_numpy(dtype=float)
                new=np.asarray([rates.loc[k,program] for program in progs])
                j=old.argmax()
                assert row.old_pick==progs[j] and row.group_pick==progs[new.argmax()]
                assert row.changed==int(j!=new.argmax())
                assert row.old_pick==base[base.method==row.arm+'_search'].program.item()
                assert np.allclose(votes.weight,old**4/sum(old**4),rtol=0,atol=1.e-9)
                if prefix:
                    newvotes=updated[updated.method==row.arm+'_vote']
                    assert newvotes.program.tolist()==progs
                    assert np.allclose(newvotes.weight,new**4/sum(new**4),rtol=0,atol=1.e-9)
                    assert row.group_pick==updated[updated.method==row.arm+'_search'].program.item()
                checks0.append(100*np.array([old[0],new[0],old[j],new[j],new.max()]))
                checks1.append([row.first_old,row.first_group,row.old_winner,row.old_winner_group,row.group_winner])
        record('25 '+prefix+'candidates and winners',checks0,checks1,1.e-8)


if __name__=='__main__':
    development()
    if '--cells' in sys.argv:
        cells()
    if '--final' in sys.argv:
        diagnostics()
        final()
        supplementary()
    if '--save' in sys.argv:
        assert '--final' in sys.argv and '--cells' in sys.argv
        save('audit',checks)
