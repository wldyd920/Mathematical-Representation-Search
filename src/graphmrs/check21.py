"""Post-plan probes. Use predictions only, do not select or refit any model."""
from itertools import combinations
from scipy.stats import kendalltau
from shared import WORK,OUT,save,np,pd
from fit21 import ARCH,TREES,TASKS,assign


def swaps(codes,fold,groups):
    lookup={c:i for i,c in enumerate(codes)}
    assert len(lookup)==len(codes)
    pairs=[]
    for i,c in enumerate(codes):
        for a,b in combinations(range(len(c)),2):
            if c[a]==c[b]:
                continue
            code=list(c)
            code[a],code[b]=code[b],code[a]
            j=lookup[''.join(code)]
            if j>i and groups[i]!=groups[j] and fold[i]==fold[j]:
                pairs.append((i,j))
    return np.array(pairs).T


def run():
    x=pd.read_csv(WORK/'cells_measured.csv',keep_default_na=False)
    frame=pd.read_csv(OUT/'21/predictions.csv.gz',keep_default_na=False,float_precision='round_trip')
    fold=assign(x.path_group.to_numpy())
    assert np.array_equal(fold,frame.fold) and np.array_equal(x.cell_id,frame.cell_id)
    l,r=swaps(x.code.values,fold,x.path_group.values)
    signature=x.code.map(lambda c:''.join(sorted(c)))+'_'+frame.fold.astype(str)
    assert np.array_equal(signature.values[l],signature.values[r])
    rec=[]
    for name in list(ARCH)+TREES+['set_tied']:
        for task in TASKS:
            y=x[task].values
            if name=='set_tied':
                s=frame['set_'+task].groupby(signature).transform('mean').to_numpy()
            else:
                s=frame[name+'_'+task].to_numpy()
            for k in range(5):
                ii=np.flatnonzero(fold==k)
                idx=ii[y[ii]>=np.quantile(y[ii],.90)]
                valid=(fold[l]==k)&(y[l]!=y[r])
                delta=(y[l]-y[r])*(s[l]-s[r])
                top=ii[np.argsort(-s[ii],kind='stable')[:5]]
                corr=kendalltau(y[idx],s[idx]).statistic
                rec.append(dict(model=name,task=task,fold=k,pairs=valid.sum(),
                          ties=(delta[valid]==0).sum(),correct=(delta[valid]>0).sum(),
                          swap_rate=((delta[valid]>0)+.5*(delta[valid]==0)).mean(),
                          top_n=len(idx),top_tau=corr if np.isfinite(corr) else 0.,
                          precision5=np.isin(top,idx).mean(),regret1=y[ii].max()-y[top[0]],
                          regret5=y[ii].max()-y[top].max(),tau=kendalltau(y[ii],s[ii]).statistic))
    by=save('21/check_by_fold',rec)
    assert (by.loc[by.model=='set_tied','swap_rate']==.5).all()
    cols=['tau','swap_rate','top_tau','precision5','regret1','regret5']
    report=by.groupby('model')[cols].mean().reset_index()
    print('pairs',len(l))
    print(save('21/check_summary',report).round(5).to_string(index=False))


if __name__=='__main__':
    run()
