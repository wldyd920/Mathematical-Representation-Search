"""Absolute accuracy forecast versus diagnostic linear solves on development tasks."""
from predict import load,mean,tensors,gap,buckets,ci,np,pd,BASE,OUT,save,ExtraTreesRegressor
from bank import probe,W
from search import CACHE2,press,dot
def main():
    meta,y=load()
    actual=y[BASE].values
    X=tensors(meta)['context']
    g=meta.group.values
    feat=[];loo=[]
    for d in meta.index:
        with np.load(CACHE2/(d+'.npz'),allow_pickle=False) as f:
            k,Y=f['k'],f['Y']
        vals=[];acc=[]
        for mask in BASE:
            gram=dot(W[mask-1],k)
            vals.append(list(probe(gram,Y).values()))
            acc.append(100*np.mean((Y-press(gram,Y)).argmax(1)==Y.argmax(1)))
        feat.append(vals)
        loo.append(acc)
    full=np.concatenate([X,np.array(feat)],axis=2)
    records=[];predictions=[]
    for fold,(tr,te) in enumerate(buckets(g)):
        values={'mean':np.tile(mean(actual[tr],g[tr]),(len(te),1)),'deletion':np.array(loo)[te]}
        for label,x in [('data_formula',X),('similarity',full)]:
            rf=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=3,n_jobs=1,random_state=765)
            rf.fit(x[tr].reshape(-1,x.shape[-1]),actual[tr].ravel())
            values[label]=rf.predict(x[te].reshape(-1,x.shape[-1])).reshape(len(te),-1)
        for j,i in enumerate(te):
            for method,v in values.items():
                records.append(dict(dataset=meta.index[i],group=g[i],method=method,fold=fold,
                    mae=np.abs(v[j]-actual[i]).mean(),gap=gap(actual[i],v[j])))
            for l,mask in enumerate(BASE):
                predictions.append(dict(dataset=meta.index[i],mask=mask,actual=actual[i,l],
                    **{key:val[j,l] for key,val in values.items()}))
    save(records,'forecast_errors');save(predictions,'forecast')
    grouped=pd.DataFrame(records).groupby(['method','group'])[['mae','gap']].mean()
    print(grouped.groupby('method').mean())
    for label in values:
        d=grouped.loc['mean']-grouped.loc[label]
        print(label,d.mae.mean(),ci(d.mae))
if __name__=='__main__':main()
