"""Pairwise comparisons, checked public scores and task-group uncertainty."""
from inputs import OUT,pd,np,save,ROOT,TASKS
from compare import source_table

def paired(df,b):
    same='AppliancePower'
    series=df.group.mask(df.dataset.isin(['Computers','RefrigerationDevices']),same)
    groups=[g.index.to_numpy() for _,g in df.groupby(series)]
    indices=np.random.default_rng(1111).integers(len(groups),size=(10000,len(groups)))
    delta=(df.prediction-df[b]).to_numpy()
    speed=(df[b+'_s']/df.prediction_s).to_numpy()
    sample=[np.concatenate([groups[i] for i in ids]) for ids in indices]
    lo,hi=np.quantile([delta[ix].mean() for ix in sample],[.025,.975])
    slo,shi=np.quantile([np.median(speed[ix]) for ix in sample],[.025,.975])
    return dict(control=b,groups=len(groups),count=len(df),prediction=df.prediction.mean(),other=df[b].mean(),
                diff=delta.mean(),low=lo,high=hi,win=(delta>1e-6).sum(),tie=(abs(delta)<=1e-6).sum(),
                loss=(delta< -1e-6).sum(),speed=np.median(speed),speed_low=slo,speed_high=shi,
                proposed_s=df.prediction_s.sum(),control_s=df[b+'_s'].sum(),aggregate_ratio=df[b+'_s'].sum()/df.prediction_s.sum(),
                faster=int((speed>1).sum()),faster_equal=int(((speed>1)&(delta>=-1e-6)).sum()))

def comparisons(df):
    reference={label:source_table(label=='uni') for label in ['multi','uni']}
    rows=[];refs=[]
    for r in df.itertuples():
        name=r.dataset.removesuffix('_eq').removesuffix('_nmv')
        source=reference[r.domain]
        methods=source.loc[name].dropna() if name in source.index else pd.Series(dtype='float64')
        counts=methods*r.test/100.
        mismatches=int(((counts-counts.round()).abs()>1.e-4).sum())
        status='direct' if name==r.dataset else 'variant'
        if methods.empty:status='missing'
        if mismatches:status='check-split'
        leader='|'.join(methods.index[methods>=methods.max()-1.e-6])
        for method,value in methods.items():
            refs.append(dict(dataset=r.dataset,source=name,method=method,accuracy=value))
        rows.append(dict(dataset=r.dataset,domain=r.domain,tests=r.test,overlap=r.overlap,public_methods=len(methods),
                  matching=status,leaders=leader,public_best=methods.max(),prediction=r.prediction,
                  gap=r.prediction-methods.max(),correct=round(r.prediction*r.test/100),
                  rank=1+(methods>r.prediction+1.e-6).sum() if len(methods) else np.nan,
                  fixed=r.fixed,full=r.full,legacy=r.legacy,delta_11F=r.prediction-r.legacy,
                  speed_11F=r.legacy_s/r.prediction_s,speed_12=r.full_s/r.prediction_s,chosen=r.prediction_chosen))
    save(refs,'public')
    save(rows,'comparison')
    return pd.DataFrame(rows)

def main():
    df=pd.concat([pd.read_csv(OUT/(name+'.csv')) for name in ('multi','uni')],ignore_index=True)
    assert list(df.dataset)==list(TASKS)
    scores=comparisons(df)
    print(scores[['dataset','prediction','public_best','gap','delta_11F','speed_11F','matching']].round(3).to_string(index=False))
    rows=[]
    for label,ix in [('all',df.train>0),('multi',df.domain=='multi'),('uni',df.domain=='uni'),
                     ('uncompressed',df.train==df.fit_rows)]:
        for method in ('legacy','full','fixed'):
            rows.append(dict(scope=label,**paired(df.loc[ix].reset_index(drop=True),method)))
    save(rows,'summary')
    print(pd.DataFrame(rows).head(3).round(3).to_string(index=False))

if __name__=='__main__':main()
