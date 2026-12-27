"""Post-hoc: which tasks drive the paper-only result? Check order-specific evidence."""
from tasks import np, pd, save, RES, origin
from papers import load, BASE, paper, get
from stats_mrs import contrast, cvfolds


def audit():
    df = pd.read_csv(RES/'12/paper_tasks.csv')
    m,t = load()
    y = t.loc[df.dataset,BASE].to_numpy()
    b = paper()
    labels = b.columns.tolist()
    for key in [x[:-5] for x in df.columns if x.endswith('_pick')]:
        sel = np.array([[labels.index(z) for z in v.split('|')] for v in df[key+'_pick']])
        chosen = np.take_along_axis(y,sel,axis=1)
        np.testing.assert_allclose(y.max(1)-chosen.max(1),df[key],atol=1e-7)
    data = []
    for key in ['measured_near','paper_global','measured_global','combined_near','random']:
        c = contrast(df,key,'paper_near')
        dif = (df[key]-df.paper_near).groupby(df.group).mean()
        jack = (dif.sum()-dif)/(len(dif)-1)
        c.update(min_jack=jack.min(),max_jack=jack.max(),most_influential=dif.abs().idxmax(),
                 most_influential_delta=dif.loc[dif.abs().idxmax()])
        data.append(c)
    print(save(data,'12/paper_audit')[['left','group_mean','low','high','group_wins','group_losses','min_jack','most_influential']].to_string(index=False))

    # Keep paper operator preferences, shuffle the link to dataset descriptors.
    sizes = get('meta','https://www.cs.ucr.edu/~eamonn/time_series_data_2018/DataSummary.csv',
                '7fe2428588c5d513b88df2c480d71e25e4f113e8ad695e21ee2057dfac53c3ac')
    x = np.log(pd.read_csv(sizes,usecols=['Name','Length','Train ','Class'],encoding_errors='replace').set_index('Name').astype(str).apply(pd.to_numeric,errors='coerce'))
    rng = np.random.default_rng(1244)
    losses = np.zeros((1001,len(df)))
    groups = np.array(list(map(origin,b.index)))
    for f,block in df.groupby('fold'):
        rows = np.flatnonzero(~np.isin(groups,block.group))
        z = x.loc[b.index[rows]].groupby(groups[rows]).mean()
        p = b.iloc[rows].groupby(groups[rows]).mean().values
        order = np.vstack([np.arange(len(p))]+[rng.permutation(len(p)) for _ in range(1000)])
        for i in block.index:
            dis = ((z-x.loc[df.dataset[i]])/z.std()).pow(2).sum(1).values
            near = np.argsort(dis,kind='stable')[:7]
            cols = p[order[:,near]].mean(1)
            ix = np.argsort(-cols,axis=1,kind='stable')[:,:2]
            losses[:,i] = y[i].max()-y[i][ix].max(1)
    np.testing.assert_allclose(losses[0],df.paper_near,atol=1e-7)
    res = pd.DataFrame(losses.T).groupby(df.group).mean().mean().values
    save([dict(actual=res[0],permutation_mean=res[1:].mean(),permutation_05=np.quantile(res[1:],.05),
               permutation_95=np.quantile(res[1:],.95),left_tail=(1+(res[1:]<=res[0]).sum())/len(res))],
         '12/paper_shuffle')
    print('permutation diagnostic',res[0],res[1:].mean(),(1+(res[1:]<=res[0]).sum())/len(res))


if __name__=='__main__':
    audit()
