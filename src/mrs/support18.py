"""Secondary sensitivity checks specified in 18-checks and 18-memory-plan."""
import numpy as np
import pandas as pd
from tasks import save
from score18 import rd,labels_for,CONTROLS,RECIPES
from stats_mrs import contrast,interval,holm
from batch18 import verify as check_batch
from lock18 import verify


def description(g,left,right):
    z=g.dropna(subset=[left,right])
    if not len(z):
        return {}
    c=contrast(z,left,right)
    a=z[left].to_numpy();b=z[right].to_numpy()
    return dict(**c,left_accuracy=a.mean(),right_accuracy=b.mean(),
                 relative_pct=(a.mean()/b.mean()-1)*100 if b.mean() else None)


def timing(s):
    rows=[]
    for other,v in rd('timing').groupby('other'):
        g=v[v.dataset.isin(s.dataset)&v.eligible_all]
        if not len(g):
            continue
        for stat in ['speed','first_speed','train_speed','predict_speed','conservative','optimistic']:
            z=g[stat].to_numpy()
            lo,hi=interval(z,stat='median')
            rows.append(dict(other=other,condition=stat,tasks=len(z),wins=int((z>1).sum()),
                       losses=int((z<1).sum()),median=np.median(z),low=lo,high=hi))
    save(rows,'18/timing_checks')
    times=rd('commitments')
    times=times[(times.pool=='sealed')&~times.limited]
    terms=[]
    for d,x in times[times.method.isin(['mrs','direct'])].groupby('dataset'):
        t=x.sort_values('sequence')
        values=t[t.method=='mrs'].total_s
        direct=t[t.method=='direct'].total_s
        a=times[(times.dataset==d)&(times.method=='mrh')]
        assert len(values)==len(direct)==3
        terms.append(dict(dataset=d,before_direct=t.method.iloc[0]=='mrs',
              first_mrs=values.iloc[0],first_direct=direct.iloc[0],direct_ratio=direct.median()/values.median(),
              first_ratio=direct.iloc[0]/values.iloc[0],mrs_first_last=values.iloc[0]/values.iloc[-1],
              direct_first_last=direct.iloc[0]/direct.iloc[-1],mrh_repeats=len(a),
              mrh_first_last=a.total_s.iloc[0]/a.total_s.iloc[-1] if len(a)==3 else None))
    save(terms,'18/order_checks')


def extra(q):
    check_batch()
    logged=rd('batch_log')
    pred=rd('batch_predictions')
    rows=[]
    for r in logged[logged.step=='done'].itertuples():
        d=r.dataset
        t,_=labels_for(d)
        p=pred[pred.dataset==d].sort_values('case').mrh_batch.to_numpy(int)
        assert len(p)==len(t)==r.test
        a=q[q.dataset==d].iloc[0]
        measured=100*(p==t).mean()
        rows.append(dict(dataset=d,pool=a.pool,group=a.group,role=r.role,train=r.train,test=r.test,
                    hit=int((p==t).sum()),accuracy=measured,mrs=a.mrs,difference=a.mrs-measured,
                    agreement=r.agreement,full_mrh=a.mrh,seconds=r.total_s,mrs_seconds=a.mrs_s))
    more=save(rows,'18/batch_scores')
    b=q.copy()
    b['batched']=b.dataset.map(more.set_index('dataset').accuracy)
    b['available']=b.mrh.combine_first(b.batched)
    b['condition']=np.select([b.mrh.notna(),b.batched.notna()],['original','batch'],default='missing')
    for k in ['mrs_limited','mrh_limited']:
        if k not in b:
            b[k]=np.nan
    b['small_pair_gap']=b.mrs_limited-b.mrh_limited
    b['full_pair_gap']=b.mrs-b.available
    b['training_gain_mrs']=b.mrs-b.mrs_limited
    b['training_gain_mrh']=b.available-b.mrh_limited
    fields='dataset pool group train test condition mrs mrh batched available full_pair_gap mrs_limited mrh_limited small_pair_gap training_gain_mrs training_gain_mrh'
    save(b[fields.split()],'18/memory_pairs')
    terms=[]
    s=b[b.pool=='sealed']
    for a,z,l,r in [
        ('original',s,'mrs','mrh'),('extended',s,'mrs','available'),
        ('recovered',s[s.condition=='batch'],'mrs','available'),
        ('limited',s,'mrs_limited','mrh_limited'),
        ('limited_same_tasks',s.dropna(subset=['mrs_limited','mrh_limited','available']),'mrs_limited','mrh_limited'),
        ('full_same_tasks',s.dropna(subset=['mrs_limited','mrh_limited','available']),'mrs','available')]:
        item=description(z,l,r)
        if item:
            terms.append(dict(scope=a,**item))
    save(terms,'18/memory_summary')
    return b


def sensitivity(b):
    s=b[b.pool=='sealed'].copy()
    s['reduced']=(s.channels!=s.seen_channels)|(s.length!=s.seen_length)
    s['all_s']=s[[m+'_s' for m in RECIPES]].sum(axis=1)
    s['brute_cost']=s.all_s/s.mrs_s
    s['saved_pct']=(1.-s.mrs_s/s.all_s)*100
    s['change']=s.mrs_pick!=s.direct_pick
    s['effect']=s.mrs-s.direct
    s['single_case_pp']=100/s.test
    s['relative_change']=s.effect/s.direct.replace(0.,np.nan)*100
    public='dataset group train test reduced mrs_pick direct_pick mrs direct effect relative_change change attainable regret mrs_s all_s brute_cost saved_pct single_case_pp'
    save(s[public.split()],'18/search_cost')
    groups={'all':s,'test50':s[s.test>=50],'test100':s[s.test>=100],
            'as_recorded':s[~s.reduced],'reshaped':s[s.reduced],'changed':s[s.change],
            'unprojected':s[s.train<=1536],'all_repeats':s[s.mrh_repetitions==3],
            'full_reference':s[s.mrh.notna()],'without_reference':s[s.mrh.isna()],
            'new_unchanged':s[s.new_source&~s.reduced&~s.audit_flag],
            'no_univariate':s[~s.single],'univariate':s[s.single]}
    rows=[];cost=[]
    for k,g in groups.items():
        if not len(g):
            continue
        for target in [*CONTROLS,'available']:
            stats=description(g,'mrs',target)
            if stats:
                rows.append(dict(scope=k,**stats))
        z=g.brute_cost.to_numpy()
        lo,hi=interval(z,stat='median')
        items=dict(scope=k,n=len(z),selected=g.mrs.mean(),best_hindsight=g.attainable.mean(),
             regret=g.regret.mean(),median=np.median(z),low=lo,high=hi,
             faster=int((z>1).sum()),saved_pct=g.saved_pct.median(),
             sum_ratio=g.all_s.sum()/g.mrs_s.sum(),sum_mrs=g.mrs_s.sum(),sum_all=g.all_s.sum())
        cost.append(items)
    save(rows,'18/sensitivity')
    save(cost,'18/search_summary')
    pairs=[('base_RH','base_R'),('base','base_RH'),('wide_RH','wide_R'),('wide','wide_RH'),
           ('wide_R','base_R'),('wide_RH','base_RH'),('wide','base'),
           ('wide_C','wide'),('wide_radial_C','wide_C'),('wide_radial_C','wide')]
    ablation=[]
    for a,c in pairs:
        item=description(s,a,c)
        ratio=s[a+'_s']/s[c+'_s']
        ablation.append(dict(**item,cost_ratio_median=ratio.median()))
    data=pd.DataFrame(ablation)
    data['holm']=holm(data.sign_p.values)
    save(data,'18/fixed_effects')
    timing(s)


if __name__=='__main__':
    verify()
    sensitivity(extra(rd('test_comparison')))
    print(rd('memory_summary')[['scope','groups','group_mean','low','high']].round(3).to_string(index=False))
    print(rd('search_summary').head(1).round(3).to_string(index=False))
