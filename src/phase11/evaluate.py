from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/phase10"))
from mrs import Classifier,metrics,partition,prepare,search,encode,learn,source,time,np,pd,save,read,torch
from development import report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from data import series,CACHE,ZipFile
from dow import ROLES
from fetch import SERIES

def evaluate(dataset,x,y,b,t,inner=None,market=False):
    if inner is None and np.bincount(y).min()==1:
        rng=np.random.default_rng(5071)
        i,j=[],[]
        for c in np.unique(y):
            ids=rng.permutation(np.flatnonzero(y==c))
            n=0 if len(ids)==1 else max(1,round(.25*len(ids)))
            i.extend(ids[n:])
            j.extend(ids[:n])
        inner=(np.array(i),np.array(j))
    ix,jx=partition(y) if inner is None else inner
    assert len(jx) and set(y[ix])==set(y)
    assert not set(ix)&set(jx)
    schema=learn(x[ix],[])
    d=prepare(encode(x[ix],schema),y[ix],encode(x[jx],schema),y[jx])
    cache={}
    methods={}
    for method in (["gp","relu"] if market else ["gp","relu","diverse"]):
        op,path=search(d,method,cache=cache)
        methods[method]=(op,path,"plain")
    if not market:
        for alt in ["adaptive","fixed","decay"]:
            methods[alt]=(*methods["gp"][:2],alt)
    rows=[]
    probs={}
    memo={}
    for method,(op,path,rule) in methods.items():
        key=(op,rule)
        if key not in memo:
            m=Classifier(rule=rule).refit(x,y,op,path)
            memo[key]=(m.predict_proba(b),m.metadata["refit_ms"])
        probs[method],ms=memo[key]
        rows.append(dict(dataset=dataset,group=source(dataset),method=method,selected=op,
                         order=" ".join(a["name"] for a in path),train=len(y),test=len(t),
                         search_ms=sum(a["train_ms"] for a in path) if method!="relu" else 0.,refit_ms=ms))
    schema=learn(x,[])
    xx,vv=encode(x,schema),encode(b,schema)
    scaler=StandardScaler().fit(xx)
    for name,model in [("logistic",LogisticRegression(C=1.,max_iter=2000)),
                       ("forest",RandomForestClassifier(n_estimators=200,random_state=317,n_jobs=1))]:
        a,v=(scaler.transform(xx),scaler.transform(vv)) if name=="logistic" else (xx,vv)
        tick=time.perf_counter()
        model.fit(a,y)
        ms=1000*(time.perf_counter()-tick)
        probs[name]=model.predict_proba(v)
        rows.append(dict(dataset=dataset,group=source(dataset),method=name,selected="",order="",
                         train=len(y),test=len(t),search_ms=0.,refit_ms=ms))
    if market:
        probs["majority"]=np.tile(np.bincount(y)/len(y),(len(t),1))
        rows.append(dict(dataset=dataset,group=dataset,method="majority",selected="",order="",
                         train=len(y),test=len(t),search_ms=0.,refit_ms=0.))
    # Scores enter only here after all selection/refit decisions.
    for row in rows:
        row.update(metrics(probs[row["method"]],t))
    return rows,probs


def stocks():
    with ZipFile(CACHE/"dow.zip") as z:
        d=pd.read_csv(z.open("dow_jones_index.data"))
    d["date"]=pd.to_datetime(d.date,format="%m/%d/%Y")
    d=d.sort_values(["date","stock"]).reset_index(drop=True)
    for col in ("open","high","low","close"):
        d[col]=d[col].str.removeprefix("$").astype(float)
    nxt=d.groupby("stock").date.shift(-1)
    tr=(d.quarter==1)&(nxt<d.date[d.quarter==2].min())
    te=d.quarter==2
    X=d[ROLES["this_week_close"]].to_numpy(float)
    y=(d.percent_change_next_weeks_price>0).astype(int).to_numpy()
    dates=d.date[tr].reset_index(drop=True)
    cut=dates.unique()[-3]
    i=np.flatnonzero(nxt[tr].to_numpy()<cut)
    j=np.flatnonzero(dates.to_numpy()>=cut)
    assert (len(i),len(j),sum(tr),sum(te))==(210,90,330,390)
    assert nxt[tr].iloc[i].max()<dates.iloc[j].min() and nxt[tr].max()<d.date[te].min()
    rows,probs=evaluate("DowJones",X[tr],y[tr],X[te],y[te],inner=(i,j),market=True)
    true=y[te]
    byweek=pd.DataFrame({m:100.*(p.argmax(1)==true) for m,p in probs.items()})
    byweek["date"]=d.date[te].dt.strftime("%Y-%m-%d").values
    z=byweek.groupby("date").mean()
    save("11","weekly",z.reset_index())
    for row in rows:
        name=row["method"]
        delta=(z.gp-z[name]).values
        s=np.random.default_rng(529).choice(delta,(10000,len(delta)),replace=True).mean(1)
        row.update(gp_minus=delta.mean(),low=np.percentile(s,2.5),high=np.percentile(s,97.5),
                   last_week_excluded=z[name].iloc[:-1].mean())
    save("11","stock",rows)
    print("stock",pd.DataFrame(rows)[["method","accuracy","nll","gp_minus","low","high","last_week_excluded"]].round(3),flush=True)


def main():
    torch.manual_seed(112)
    x=np.random.default_rng(1).normal(size=(24,2))
    Classifier(method="relu",seeds=(43,)).fit(x,np.arange(24)%2)
    stocks()
    records=[]
    overlap=[]
    for name in SERIES:
        x,y=series(name,"TRAIN")
        b,t=series(name,"TEST")
        assert np.isfinite(x).all() and np.isfinite(b).all() and x.shape[1]==b.shape[1]
        keys,y=np.unique(y,return_inverse=True)
        assert set(t)==set(keys)
        t=np.searchsorted(keys,t)
        seen=set(row.tobytes() for row in x+0.)
        dup=sum(row.tobytes() in seen for row in b+0.)
        overlap.append(dict(dataset=name,matches=dup,train=len(y),test=len(t),width=x.shape[1],
                            classes=len(keys),min_train_class=np.bincount(y).min()))
        rows,_=evaluate(name,x,y,b,t)
        records.extend(rows)
        print(name,"done",flush=True)
    save("11","overlap",overlap)
    report("11",records)


if __name__=="__main__":
    main()
