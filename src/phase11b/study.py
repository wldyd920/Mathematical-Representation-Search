from local import fit_score,dilations,np
from download import SELECTED,pd,ROOT,sys
sys.path.insert(0,str(ROOT/"src/phase10"))
from mrs import Classifier,save,read,time
from data import series
from predict import bootstrap


def main():
    published=read("11b","published").set_index("dataset")
    assert set(SELECTED)==set(published.index)
    records=[]
    for name in SELECTED:
        x,y=series(name,"TRAIN")
        v,t=series(name,"TEST")
        classes,y=np.unique(y,return_inverse=True)
        assert set(t)==set(classes) and np.isfinite(x).all() and np.isfinite(v).all()
        t=np.searchsorted(classes,t)
        trainset=set(row.tobytes() for row in x+0.)
        item=dict(dataset=name,train=len(y),test=len(t),length=x.shape[1],
                  overlap=sum(row.tobytes() in trainset for row in v+0.),
                  min_train_class=np.bincount(y).min(),scales=" ".join(map(str,dilations(x.shape[1]))))
        predictions={}
        for method in np.random.default_rng(len(x)).permutation(["raw","single","multi","permuted","gp"]):
            tic=time.perf_counter()
            if method=="gp":
                if np.bincount(y).min()==1:
                    raise ValueError("Singleton requires an explicit validation split")
                model=Classifier().fit(x,y)
                predictions[method]=model.predict(v)
                item["gp_choice"]=model.metadata["activation"]
            else:
                predictions[method],item[method+"_width"]=fit_score(x,y,v,method)
            item[method+"_ms"]=1000*(time.perf_counter()-tic)
        assert item["single_width"]==item["multi_width"]==item["permuted_width"]
        for k,p in predictions.items():
            item[k]=100*np.mean(p==t)
        for model,accuracy in published.loc[name].items():
            correct=accuracy*len(v)/100
            item[model]=accuracy if abs(correct-round(correct))<.001 else np.nan
        records.append(item)
        print(name,item["multi"],flush=True)
    w=pd.DataFrame(records)
    save("11b","results",w)
    tests=[]
    for k in ["single","raw","permuted","gp","HC2","MR-Hydra","multi"]:
        v=(w.multi-w[k]).dropna()
        gain,lo,hi=bootstrap(v)
        tests.append(dict(reference=k,n=len(v),accuracy=w[k].mean(),difference=gain,
                          low=lo,high=hi,wins=sum(v>1e-6),losses=sum(v< -1.e-6),
                          median_ms=w[k+"_ms"].median() if k+"_ms" in w else None))
    save("11b","summary",tests)
    print(pd.DataFrame(tests).round(3).to_string(index=False))


if __name__=="__main__":
    main()
