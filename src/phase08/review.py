from rules import *


def review():
    t=read("08","trials")
    assert len(t)==1575 and np.isfinite(t.select_dtypes("number")).all().all()
    records=[]
    for key in ["accuracy","nll","ece","brier"]:
        x=t[t.step==32].groupby(["group","rule"])[key].mean().unstack()
        for m in ("plain","fixed","decay"):
            delta=(x.adaptive-x[m])*(1 if key=="accuracy" else -1)
            gain,lo,hi=bootstrap(delta)
            records.append(dict(metric=key,reference=m,gain=gain,median=np.median(delta),
                                low=lo,high=hi,wins=sum(delta>1.e-6),losses=sum(delta< -1.e-6),
                                drop_largest=delta.drop(delta.idxmax()).mean()))
    print(pd.DataFrame(records).round(4).to_string(index=False))
    save("08","sensitivity",records)


if __name__=="__main__":
    review()
