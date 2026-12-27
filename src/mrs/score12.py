"""Phase 2. No model fitting. Check prediction files against precommitted hashes."""
from tasks import np,pd,RES,save,truth,digest,origin
from probe12 import STAGE,LOCKED,ALL,locked,commits
from stats_mrs import contrast,holm
from public_scores import references,public,best


def score():
    assert locked()
    ref=references()
    log=pd.read_csv(RES/'12/test_predictions.csv')
    test=pd.DataFrame(commits())
    keys=['dataset','method','rep','hash','selected','training_rows']
    pd.testing.assert_frame_equal(test[keys],log[keys])
    external,records,measures=[],[],[]
    for d in ALL:
        runs=log[log.dataset==d]
        a=runs.iloc[0]
        row={k:a[k] for k in ('dataset','group','pool','train','test','classes','channels','length',
                               'overlap','test_repeated','fit','disjoint','meta_n')}
        assert a.group==origin(d)
        tab=public(ref,d,a.channels,a.test)
        row.update(best(tab))
        external.append(tab)
        with np.load(STAGE/(d+'.npz'),allow_pickle=False) as z:
            labels=z['classes']
            y=truth(d)
            assert len(y)==a.test and set(y)<=set(labels)
            t=np.searchsorted(labels,y)
            mask=~z['overlap']
            for method,h in runs.groupby('method'):
                assert len(h)==(3 if method in LOCKED else 1)
                p=z[method]
                assert len(p)==len(t) and h.hash.nunique()==1 and digest(p)==h.hash.iloc[0]
                ok=(p==t)
                val=100*ok.mean()
                clean=100*ok[mask].mean() if mask.any() else np.nan
                row[method]=val
                row[method+'_s']=h.seconds.median()
                row[method+'_clean']=clean
                row[method+'_correct']=int(ok.sum())
                row[method+'_pick']=h.selected.iloc[0]
                measures.append(dict(dataset=d,group=origin(d),pool=a.pool,method=method,
                        correct=ok.sum(),n=len(t),accuracy=val,clean_correct=ok[mask].sum(),
                        clean_n=mask.sum(),clean=clean,chosen=h.selected.iloc[0],
                        repetitions=len(h),seconds=h.seconds.median(),
                        time_min=h.seconds.min(),time_max=h.seconds.max(),n_families=int(h.families.iloc[0]),
                        pilot_rows=int(h.pilot_n.iloc[0]),meta_n=int(h.meta_n.iloc[0]) if method!='size85' else 85,
                        predicted_gain=h.gain_hat.iloc[0],observed_vs_fixed=val-100*(z['fixed']==t).mean()))
        row['speed']=row['full_s']/row['mrs12_s']
        row['gap']=row['mrs12']-row['best']
        records.append(row)
    df=save(records,'12/test_comparison')
    save(measures,'12/test_metrics')
    save(pd.concat(external,ignore_index=True),'12/test_public')
    s=df[df.pool=='probe']
    summary=[]
    for scope,part in [('primary',s),('new_sources',s[s.disjoint]),('paper',df[df.pool=='paper'])]:
        for k in ['fixed','legacy','corrected','random','full','pilot','stop','size85']:
            if k=='size85' and scope!='new_sources':
                continue
            z=part.dropna(subset=['mrs12',k])
            if len(z)==0:
                continue
            combined=contrast(z,'mrs12',k)
            clean=z.dropna(subset=['mrs12_clean',k+'_clean'])
            combined['delta_clean']=contrast(clean,'mrs12_clean',k+'_clean')['group_mean'] if len(clean) else np.nan
            summary.append(dict(scope=scope,accuracy=z.mrs12.mean(),control=z[k].mean(),
                median_speed=np.median(z[k+'_s']/z.mrs12_s),**combined))
    out=pd.DataFrame(summary)
    joint=(out.scope=='primary')&out.right.isin(['fixed','legacy'])
    out.loc[joint,'p_adj']=holm(out.loc[joint,'sign_p'])
    out.loc[joint,'pass']=((out.group_mean>=1.)&(out.low>0)&(out.p_adj<.05))[joint]
    save(out,'12/test_contrasts')
    print(out[out.scope=='primary'][['right','accuracy','control','group_mean','low','high','p_adj','median_speed']].round(4).to_string(index=False))
    print('public results >= top of matched subset')
    print(s[s.gap>=-1.e-6][['dataset','mrs12','public_n','best','gap']].round(3).to_string(index=False))


if __name__=='__main__':
    score()
