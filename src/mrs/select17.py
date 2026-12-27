"""Exploratory controls fixed after initial scale/forecast results, on the same folds."""
import numpy as np
import pandas as pd
from predict17 import load_tables,flat,RECIPES,OPS,Predictor,RES,save,digest,contrast
from stats_mrs import interval,holm

RIDGE=['relative_static','relative_short','relative_joint']


def remove_one(frame,a,b):
    by=frame.assign(_gap=frame[a]-frame[b]).groupby('group')._gap.mean()
    minus=(by.sum()-by)/(len(by)-1)
    return dict(min_loo=minus.min(),max_loo=minus.max(),worst_without=minus.idxmin(),best_without=minus.idxmax())


def relative(t,folds):
    X={'relative_static':t['static'],'relative_short':t['short'],'relative_joint':t['pilot']}
    A=t['y']
    center=A-A.mean(1,keepdims=True)
    scores={}
    for tag,z in X.items():
        q=z-z.mean(1,keepdims=True)
        p=np.full_like(A,np.nan)
        for i,g in folds.groupby('fold'):
            def loc(s):
                return np.flatnonzero(np.isin(t['dev'],g[g.role==s].dataset))
            fit,test=loc('proper'),loc('predict')
            assert np.isnan(p[test]).all()
            md=Predictor.fit(*flat(q[fit],center[fit],t['group'][fit]))
            p[test]=md.predict(q[test])
        assert np.isfinite(p).all()
        scores[tag]=p
    return scores


def run():
    t=load_tables()
    A=t['y']
    f=pd.read_csv(RES/'17/forecast_folds.csv')
    timings=pd.read_csv(RES/'17/forecast_input_cost.csv').set_index('dataset').loc[t['dev']]
    s=pd.read_csv(RES/'17/scale_splits.csv').set_index('dataset').loc[t['dev']]
    all_forecasts=pd.read_csv(RES/'17/forecast.csv')
    z=all_forecasts[all_forecasts['mode']=='pilot']
    pred=z.pivot(index='dataset',columns='recipe',values='pred').loc[t['dev'],list(RECIPES)].to_numpy()
    pcost=(timings.stat_s+timings.pilot_s).values
    prior=z[z.chosen==1].set_index('dataset').loc[t['dev']]
    b=t['short']
    scores={'pilot':pred,'hit':b[:,:,0],'mse':-b[:,:,1],'gap':b[:,:,2],**relative(t,f)}
    same=np.equal(b[:,:3,:],b[:,3:6,:])
    assert same.all()
    zagg=[];scores_mat=[];idx=np.arange(len(A))
    names=np.array(RECIPES)
    order=np.r_[np.arange(3,8),np.arange(3)]
    B=RECIPES.index('wide')
    for mode,q in list(scores.items()):
        alternatives=[(mode,q.argmax(1))]
        if mode in ('hit','mse','gap'):
            alternatives.append((mode+'_big',order[q[:,order].argmax(1)]))
        for tag,ix in alternatives:
            if tag=='pilot':
                np.testing.assert_array_equal(prior.recipe,names[ix])
            for i,j in enumerate(ix):
                a=t['time'][i,B]
                secs=t['time'][i,j]
                x=q[i]-q[i].mean()
                y=A[i]-A[i].mean()
                zagg.append(dict(dataset=t['dev'][i],group=t['group'][i],selector=tag,choice=names[j],
                     n=s.fit.iloc[i],channels=s.channels.iloc[i],picked=A[i,j],regret=A[i].max()-A[i,j],
                     speed=a/secs,with_pilot=a/(secs+pcost[i]),tie=int(np.sum(q[i]==q[i,j])),
                     centered_abs=float(np.mean(abs(x-y))) if mode not in ('hit','mse','gap') else None))
            if tag in RIDGE:
                scores_mat.extend(dict(dataset=d,selector=tag,**dict(zip(RECIPES,vals))) for d,vals in zip(t['dev'],q))
    save(scores_mat,'17/relative_scores')
    data=save(zagg,'17/selector_checks')
    pivot=data.pivot(index=['dataset','group'],columns='selector',values='picked').reset_index()
    other=pd.DataFrame(A,index=t['dev'],columns=RECIPES)
    other.index.name='dataset'
    m=pd.read_csv(RES/'17/mrh.csv').set_index('dataset')
    other['mrh']=m.acc
    other['attainable']=other[list(RECIPES)].max(axis=1)
    other['fit']=s.fit
    other['channels']=s.channels
    q=pivot.join(other,on='dataset')
    groups=['all','small','large','single','multi']
    mask=[np.ones(len(q),dtype=bool),q.fit<=96,q.fit>96,q.channels==1,q.channels>1]
    scores=[]
    for col,g in data.groupby('selector'):
        vals=g.groupby('group').mean(numeric_only=True)
        scores.append(dict(selector=col,group_mean=vals.picked.mean(),dataset_mean=g.picked.mean(),regret=vals.regret.mean(),
                  speed=g.speed.median(),with_pilot=g.with_pilot.median(),ties=(g.tie>1).sum(),
                  centered_mae=vals.centered_abs.mean()))
    out=save(scores,'17/selector_summary')
    print(out.round(3).to_string(index=False))
    diff=[]
    for name,sl in zip(groups,mask):
        x=q.loc[sl]
        for r in ['hit','hit_big','mse','mse_big','gap','gap_big','wide','wide_radial_C','mrh','base','base_R',
                  'attainable',*RIDGE]:
            diff.append(dict(scope=name,**contrast(x,'pilot',r),**remove_one(x,'pilot',r)))
    sel=[]
    for method in RIDGE:
        for r in ['pilot','wide_radial_C','hit','hit_big','mse','mse_big','gap','gap_big']:
            sel.append(dict(scope='all',**contrast(q,method,r),**remove_one(q,method,r)))
    for row,p in zip(sel,holm([u['sign_p'] for u in sel])):
        row.update(holm=p,pass_pair=bool(p<.05 and row['low']>0 and row['group_mean']>=.5))
    z=save(diff+sel,'17/selector_contrasts')
    print(z[(z.scope=='all')&(z.left=='pilot')][['right','group_mean','low','high','min_loo','max_loo']].round(3).to_string(index=False))
    err=prior[['group','value','pred','mae','width','hit','recipe']].copy()
    err['observations']=s.fit
    err['channels']=s.channels
    err['small']=s.fit<=96
    err['max_in_group']=err.groupby('group').mae.transform('max')
    err['worst_decile']=err.mae>=err.mae.quantile(.9)
    save(err.sort_values('mae',ascending=False).reset_index(),'17/selector_tail')
    print('pilot error pct 50 90 100',err.mae.quantile([.5,.9,1]).values)
    print('small vs large',err.groupby('small').mae.mean().values)
    print('cost small large',data[data.selector=='pilot'].groupby(data.n<=96).with_pilot.median().values)
    for k in [0,1,2]:
        print('score choice equality',k,(data[data.selector=='pilot'].choice.to_numpy()==data[data.selector==['hit','mse','gap'][k]].choice.to_numpy()).mean())


if __name__=='__main__':
    run()
