"""Scoring step. Run only after the per-case prediction manifest is published."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from tasks import POOLS,RES,DEVELOPMENT,truth,new,digest,origin,save
from lock18 import PHASE,verify,ALL,NAMES,RECIPES
from public_scores import references,public,best
from stats_mrs import contrast,interval,holm

CONTROLS=['direct','wide','wide_radial_C','mrh']
METHODS=['mrs',*NAMES[1:]]
DEV_GROUPS=set(map(origin,DEVELOPMENT))
RISK={'MixedShapesRegularTrain','PLAID_eq','MelbournePedestrian_nmv'}


def rd(k):
    return pd.read_csv(PHASE/(k+'.csv'))


def labels_for(d):
    x,y,_=new(d)
    classes=np.unique(y)
    t=truth(d)
    if not set(t)<=set(classes):
        raise ValueError('class absent from TRAIN, check task '+d)
    return np.searchsorted(classes,t),classes


def balanced(p,t):
    classes=np.unique(t)
    return np.mean([(p[t==k]==k).mean() for k in classes])*100


def eligible(row):
    return dict(new_source=origin(row.dataset) not in DEV_GROUPS,
           single=row.channels==1,above_training_range=row.train>768,
           audit_flag=row.dataset in RISK)


def cases():
    verify()
    logs=rd('commitments');guesses=rd('predictions');inputs=rd('inputs')
    assert len(ALL)==len(inputs)==32
    trials=[];measure=[];ref_table=[];effects=[];scores=[]
    refs=references()
    for meta in inputs.itertuples(index=False):
        d=meta.dataset
        related=logs[logs.dataset==d]
        f=guesses.loc[guesses.dataset==d].sort_values('case')
        t,classes=labels_for(d)
        assert digest(classes)==meta.classes_hash and len(t)==meta.test
        keep=f.overlap.to_numpy()==0
        assert (~keep).sum()==meta.overlap
        panel=public(refs,d,meta.channels,len(t))
        ref_table.append(panel)
        row=dict(**meta._asdict(),**eligible(meta),**best(panel))
        assert np.isfinite(row['public_n'])
        ref=f.mrs.to_numpy()
        for (method,limited),a in related.groupby(['method','limited']):
            key=method+('_limited' if limited else '')
            p=f[key].to_numpy(np.int32)
            assert a.hash.nunique()==1 and a.recipe.nunique()==1 and digest(p)==a.hash.iloc[0]
            hit=p==t
            correct=int(hit.sum())
            acc=100*correct/len(t)
            clean=100*hit[keep].mean() if keep.any() else np.nan
            ba=balanced(p,t)
            repeat=len(a)
            sec=a.total_s.median()
            row[key]=acc
            row[key+'_correct']=correct
            row[key+'_balanced']=ba
            row[key+'_clean']=clean
            row[key+'_s']=sec
            row[key+'_pick']=a.recipe.iloc[0]
            row[key+'_mb']=a.increment_mib.median()
            row[key+'_repetitions']=repeat
            measure.append(dict(dataset=d,pool=meta.pool,group=origin(d),method=key,recipe=a.recipe.iloc[0],
              train=int(a.fit.iloc[0]),test=len(p),correct=correct,accuracy=acc,balanced=ba,
              clean_n=int(keep.sum()),clean_correct=int(hit[keep].sum()),clean=clean,
              fit_s=a.fit_s.median(),predict_s=a.predict_s.median(),seconds=sec,first_s=a.total_s.iloc[0],
              low_s=a.total_s.min(),high_s=a.total_s.max(),sampled_mib=a.sampled_mib.median(),
              increment_mib=a.increment_mib.median(),initial_mib=a.start_mib.median(),
              process_mib=a.process_mib.max(),repetitions=repeat,hash=a.hash.iloc[0]))
            if method=='mrs' and not limited:
                for k in ['estimate','lower_pct','upper_pct','fit_seconds','lower_seconds','upper_seconds','post','basis','pilot_n']:
                    row[k]=a[k].iloc[0]
            if not limited and method in CONTROLS:
                positive=int(((ref==t)&~hit).sum())
                negative=int(((ref!=t)&hit).sum())
                pp=binomtest(positive,positive+negative,.5).pvalue if positive+negative else 1.
                effects.append(dict(dataset=d,group=origin(d),pool=meta.pool,other=key,
                    mrs_only=positive,other_only=negative,both=int(((ref==t)&hit).sum()),
                    neither=int(((ref!=t)&~hit).sum()),difference=100*(positive-negative)/len(t),exact_p=pp))
        assert 'mrs' in row and all(k in row for k in RECIPES)
        a=np.array([row[k] for k in RECIPES])
        row['attainable']=float(a.max())
        row['regret']=row['attainable']-row['mrs']
        row['oracle_formulas']='|'.join(k for k,q in zip(RECIPES,a) if abs(q-a.max())<1.e-9)
        row['gap']=row['mrs']-row['best']
        row['relative_pct']=row['gap']/row['best']*100 if row['best'] else np.nan
        row['ratio']=row.get('mrh_s',np.nan)/row['mrs_s']
        row['forecast_error']=abs(row['estimate']-row['mrs'])
        row['covered']=row['lower_pct']<=row['mrs']<=row['upper_pct']
        scores.append(row)
    save(pd.concat(ref_table,ignore_index=True),'18/test_public','%.14g')
    q=save(scores,'18/test_comparison','%.14g')
    m=save(measure,'18/test_metrics','%.14g')
    e=pd.DataFrame(effects)
    primary=e.pool=='sealed'
    e.loc[primary,'holm']=holm(e.loc[primary,'exact_p'].values)
    save(e,'18/discordance')
    return q,m


def conditions(q):
    s=q[q.pool=='sealed']
    return {'sealed':s,'new_source':s[s.new_source],'safer_split':s[~s.audit_flag],
            'intersection':s[(~s.audit_flag)&s.new_source],
            'single':s[s.single],'multi':s[~s.single],'small':s[s.train<=768],
            'large':s[s.train>768],'projected':s[s.train>1536],
            'oracle':q[q.pool=='oracle']}


def speed(g,k):
    a=g[k+'_s'].to_numpy();b=g.mrs_s.to_numpy()
    r=a/b
    lo,hi=interval(r,stat='median')
    return dict(median=np.median(r),slowest=np.min(r),fastest=np.max(r),low=lo,high=hi,
           faster=int((r>1).sum()),slower=int((r<1).sum()),total=a.sum()/b.sum(),
           mrs_time=np.median(b),base_time=np.median(a),mrs_mib=g.mrs_mb.median(),other_mib=g[k+'_mb'].median(),
           smaller=int((g.mrs_mb<g[k+'_mb']).sum()))


def analyze(q,m):
    primary=q[q.pool=='sealed']
    assert primary.group.nunique()==len(primary)==30
    out=[];pairs=[];cost=[]
    for scope,z in conditions(q).items():
        if z.empty:
            continue
        for k in METHODS:
            if k not in z:
                continue
            g=z.dropna(subset=[k,'mrs'])
            if g.empty:
                continue
            out.append(dict(scope=scope,method=k,n=len(g),groups=g.group.nunique(),avg=g[k].mean(),
              avg_paired_mrs=g.mrs.mean(),median=g[k].median(),balanced=g[k+'_balanced'].mean(),
              clean=g[k+'_clean'].mean(),pooled=100*g[k+'_correct'].sum()/g.test.sum(),
              correct=int(g[k+'_correct'].sum()),n_test=int(g.test.sum()),seconds=g[k+'_s'].median()))
            if k=='mrs':
                continue
            for suffix in ['','_balanced','_clean']:
                cols=['mrs'+suffix,k+suffix]
                group=g.dropna(subset=cols)
                if len(group)<1:
                    continue
                a=contrast(group,*cols)
                delta=group[cols[0]]-group[cols[1]]
                gap=(delta.sum()-delta)/(len(group)-1) if len(group)>1 else delta*np.nan
                pairs.append(dict(scope=scope,metric=suffix or 'accuracy',other=k,**a,
                          worst_without=gap.min(),best_without=gap.max()))
            cost.append(dict(scope=scope,other=k,paired=len(g),**speed(g,k)))
    score=save(out,'18/summary')
    test=pd.DataFrame(pairs)
    family=(test.metric=='accuracy')&(test.scope=='sealed')&(test.other.isin(CONTROLS))
    family_ps=[test.loc[family&(test.other==k),'sign_p'].iloc[0] if any(family&(test.other==k)) else 1. for k in CONTROLS]
    for k,p in zip(CONTROLS,holm(family_ps)):
        test.loc[family&(test.other==k),'holm']=p
    test.loc[family,'pass_accuracy']=(test.group_mean>=.5)&(test.low>0)&(test.holm<.05)
    t=save(test,'18/contrasts')
    speed_table=pd.DataFrame(cost)
    for i,r in speed_table.iterrows():
        diff=t.loc[(t.scope==r.scope)&(t.metric=='accuracy')&(t.other==r.other),'low'].iloc[0]
        speed_table.loc[i,'acc_lower']=diff
        speed_table.loc[i,'pass_speed']=bool(r.scope=='sealed' and r.other in CONTROLS and
                             diff>-.5 and r['median']>=1.5 and r.low>1)
    j=save(speed_table,'18/cost')
    timing=[]
    for other in ['mrh','direct']:
        v=m[(m.pool=='sealed') & (m.method==other)].set_index('dataset')
        g=m[(m.pool=='sealed') & (m.method=='mrs')].set_index('dataset').loc[v.index]
        q0=primary.set_index('dataset').loc[v.index]
        for d,r in v.iterrows():
            s=g.loc[d]
            timing.append(dict(dataset=d,other=other,reps=r.repetitions,
                 delta=s.accuracy-r.accuracy,eligible_all=r.repetitions==3,
                 speed=r.seconds/s.seconds,train_speed=r.fit_s/s.fit_s,predict_speed=r.predict_s/s.predict_s,
                 first_speed=r.first_s/s.first_s,conservative=r.low_s/s.high_s,optimistic=r.high_s/s.low_s,
                 increment_saved=r.increment_mib-s.increment_mib,resident_saved=r.sampled_mib-s.sampled_mib,
                 frac_saved=100*(r.increment_mib-s.increment_mib)/r.increment_mib if r.increment_mib>0 else np.nan))
    save(timing,'18/timing')
    print(score[score.scope=='sealed'][['method','n','avg','balanced','clean','seconds']].round(3).to_string(index=False))
    print(t[family][['other','group_mean','low','high','group_wins','group_ties','group_losses','holm']].round(3).to_string(index=False))
    print(j[(j.scope=='sealed')&j.other.isin(CONTROLS)][['other','paired','median','low','high','faster','pass_speed']].round(3).to_string(index=False))


if __name__=='__main__':
    analyze(*cases())
