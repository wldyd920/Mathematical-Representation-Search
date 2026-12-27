"""Stage 12.1. Matched pooling families from SelF-Rocket and independent measurements."""
from tasks import np, pd, ROOT, CACHE, save, origin
from predict import load, paper, BASE, gap
import sys
sys.path.insert(0,str(ROOT/'src'))
from cycle2.transfer import get
from stats_mrs import contrast, cvfolds


def profile(train,groups,test,x,y,k=None):
    tab = pd.DataFrame(y[train],index=groups[train]).groupby(level=0).mean()
    dims = pd.DataFrame(x[train],index=groups[train]).groupby(level=0).mean()
    if k:
        z = (dims.values-test)/np.maximum(dims.std().values,1.e-6)
        choice = np.argsort((z*z).sum(1),kind='stable')[:k]
        tab = tab.iloc[choice]
    return tab.mean(0).values


def centered(y):
    return y-y.mean(1,keepdims=True)


def main():
    m,t = load()
    b = paper()
    y = t[BASE].to_numpy()
    p = b.to_numpy()
    source = get('meta','https://www.cs.ucr.edu/~eamonn/time_series_data_2018/DataSummary.csv',
                 '7fe2428588c5d513b88df2c480d71e25e4f113e8ad695e21ee2057dfac53c3ac')
    sizes = pd.read_csv(source,usecols=['Name','Length','Train ','Class'],encoding_errors='replace').set_index('Name')
    a = np.log(sizes.loc[m.index].to_numpy(float))
    h = np.log(sizes.loc[b.index].to_numpy(float))
    gm, gp = np.array(list(map(origin,m.index))), np.array(list(map(origin,b.index)))
    assert np.isfinite(p).all() and np.isfinite(y).all() and p.shape==(34,15) and y.shape==(48,15)
    rng = np.random.default_rng(1201)
    result = []
    for fold,tr,te in cvfolds(gm):
        old = np.flatnonzero(~np.isin(gp,gm[te]))
        assert not (set(gp[old])&set(gm[te]))
        for i in te:
            row = dict(dataset=m.index[i],group=gm[i],fold=fold,measured_n=len(tr),paper_n=len(old),
                       random=gap(y[i],None))
            for name,k in [('global',None),('near',7)]:
                meas = profile(tr,gm,a[i],a,centered(y),k)
                text = profile(old,gp,a[i],h,centered(p),k)
                for tag,r in [('paper',text),('measured',meas),('combined',.5*(text+meas))]:
                    row[tag+'_'+name] = gap(y[i],r)
                    row[tag+'_'+name+'_pick'] = '|'.join(b.columns[np.argsort(-r,kind='stable')[:2]])
                row['shuffled_'+name] = np.mean([gap(y[i],.5*(rng.permutation(text)+meas)) for _ in range(100)])
            result.append(row)
    df = save(result,'12/paper_tasks')
    keys = ['random']+[k+'_'+n for n in ('global','near') for k in ('paper','measured','combined','shuffled')]
    print(df.groupby('group')[keys].mean().mean().round(3))
    cs = [contrast(df,'measured_'+n,'combined_'+n) for n in ('global','near')]
    print(save(cs,'12/paper_contrasts')[['group_mean','low','high']])


if __name__=='__main__':
    main()
