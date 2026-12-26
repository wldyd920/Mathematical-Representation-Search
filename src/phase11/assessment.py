from evaluate import read,save,pd,np,SERIES
from predict import bootstrap


def main():
    p=read("11","performance")
    t=read("11","overlap").set_index("dataset")
    assert set(p.dataset)==set(SERIES) and len(p)==96
    r=read("11","published").set_index("dataset")
    # All reported accuracies must be feasible counts on this test size.
    delta=r.mul(t.test,axis=0)/100
    inconsistency=abs(delta-delta.round())
    print("rounding check",inconsistency.max().max())
    # Keep discrepancies in published.csv for audit. Only compare feasible test counts.
    problems=[]
    for (dataset,key),gap in inconsistency.stack().items():
        if gap>.001:
            problems.append(dict(dataset=dataset,method=key,reported=r.loc[dataset,key],
                                 test=t.loc[dataset,"test"],fractional_correct=delta.loc[dataset,key]))
    if problems:
        save("11","quarantine",problems)
    assert len(problems)==1 and problems[0]["dataset"]=="Chinatown" and problems[0]["method"]=="PF"
    r=r.mask(inconsistency>.001)
    w=p.pivot(index="dataset",columns="method",values="accuracy")
    joined=w.join(r)
    save("11","scoreboard",joined.reset_index())
    rows=[]
    for method in joined:
        diff=(w.gp-joined[method]).dropna()
        avg,lo,hi=bootstrap(diff)
        rows.append(dict(reference=method,n=len(diff),source="local" if method in w else "published",
                         average=joined[method].mean(),gp_difference=avg,low=lo,high=hi,
                         wins=sum(diff>1e-5),losses=sum(diff< -1e-5),ties=sum(abs(diff)<=1e-5)))
    save("11","references",rows)
    sensitivity=[]
    for name,mask in [("all",t.test>0),("no_singleton",t.min_train_class>1),
                      ("no_exact_match",t.matches==0),("both",(t.matches==0)&(t.min_train_class>1))]:
        small=w.loc[t.index[mask]]
        m,lo,hi=bootstrap(small.gp-small.relu)
        sensitivity.append(dict(selection=name,n=len(small),gp=small.gp.mean(),relu=small.relu.mean(),
                                difference=m,low=lo,high=hi))
    save("11","sensitivity",sensitivity)
    rs=[]
    for metric in ["accuracy","nll","brier"]:
        tab=p.pivot(index="dataset",columns="method",values=metric)
        for m in ("gp","fixed","decay"):
            d=(tab.adaptive-tab[m])*(1 if metric=="accuracy" else -1)
            mean,lo,hi=bootstrap(d)
            rs.append(dict(metric=metric,against=m,adaptive_gain=mean,low=lo,high=hi))
    save("11","smoothing",rs)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(sensitivity).round(3).to_string(index=False))
    print(pd.DataFrame(rs).round(4).to_string(index=False))
    print(joined[["gp","relu","HC2","MR-Hydra"]].round(2).to_string())


if __name__=="__main__":
    main()
