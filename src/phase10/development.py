from mrs import *
from data import ROLES
from tempfile import TemporaryDirectory


def report(stage,records,primary="gp",ref="relu"):
    save(stage,"performance",records)
    g=pd.DataFrame(records).groupby(["group","method"])[["accuracy","nll","brier","search_ms","refit_ms"]].mean()
    summary=g.groupby("method").mean().reset_index()
    save(stage,"macro",summary)
    pairs=[]
    for metric in ("accuracy","nll","brier"):
        w=g[metric].unstack()
        for method in w.columns:
            if method==primary:
                continue
            delta=(w[primary]-w[method])*(1 if metric=="accuracy" else -1)
            mean,lo,hi=bootstrap(delta)
            pairs.append(dict(metric=metric,method=primary,reference=method,gain=mean,low=lo,high=hi,
                              wins=sum(delta>1e-6),losses=sum(delta< -1e-6)))
    save(stage,"paired",pairs)
    print(summary.round(4).to_string(index=False))
    print(pd.DataFrame(pairs).query("metric=='accuracy'").round(4).to_string(index=False))


def main():
    records=[]
    test=read("05","trials").query("steps==32").groupby(["dataset","activation"])
    with TemporaryDirectory() as temp:
        for f in tasks():
            cache={k:(t.accuracy.mean(),t.ms.sum()) for k in NAMES for t in [test.get_group((f.name,k))]}
            memo={}
            for method in ("relu","diverse","gp"):
                op,path=search(None,method,cache=cache)
                if op not in memo:
                    m=Classifier(method=method,categorical=ROLES.get(f.name,())).refit(f.source,f.y,op,path)
                    p=m.predict_proba(f.target)
                    fn=Path(temp)/"model.npz"
                    m.save(fn)
                    loaded=Classifier.load(fn)
                    diff=abs(p-loaded.predict_proba(f.target)).max()
                    assert diff<=1.e-6
                    memo[op]=(metrics(p,f.labels),m.metadata["refit_ms"],diff)
                scores,ms,diff=memo[op]
                records.append(dict(dataset=f.name,group=source(f.name),method=method,selected=op,
                                    search_ms=sum(r["train_ms"] for r in path),
                                    refit_ms=ms,reload_max_abs=diff,**scores))
            print(f.name,flush=True)
    report("10",records)


if __name__=="__main__":
    main()
