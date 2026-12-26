"""Recheck source partitions, budgets and sensitivity to identical inputs."""
from search import *
from predict import folds,BEFORE

def verify():
    profile=read("05","data").set_index("dataset")
    pred=read("05","predictions")
    tr=read("05","trials")
    assert len(tr)==35*12*2*3 and len(pred)==35*12*2
    for i,a,b in folds(profile):
        assert set(b)==set(pred[pred.fold==i].dataset)
        assert not set(profile.loc[a].group)&set(profile.loc[b].group)
    order=["dataset","activation","steps"]
    for col in ("accuracy","ms"):
        actual=tr.groupby(order)[col].mean().sort_index()
        stored=pred.set_index(order)[col].sort_index()
        np.testing.assert_allclose(actual,stored,atol=1.e-6)
    r=read("06","replay")
    assert np.all(np.diff(r[[f"k{i}" for i in range(1,7)]].values,axis=1)<1e-6)
    old=read("05","regret").query("steps==32 and method=='D'").set_index("dataset")
    repeat=r[r.method=="D"].set_index("dataset").loc[old.index]
    np.testing.assert_allclose(old.top2,repeat.k2,atol=1e-6)
    overlap=[]
    for f in tasks():
        x,y,v,t=split(f)
        seen=set(map(tuple,x.numpy()))
        overlap.append(dict(dataset=f.name,held=len(t),matches=sum(tuple(row) in seen for row in v.numpy())))
    save("06","overlap",overlap)
    clean={r["dataset"] for r in overlap if not r["matches"]}
    z=r[r.dataset.isin(clean)].groupby(["group","method"]).k4.mean().unstack()
    print("no matches",len(clean),z.mean().round(3).to_dict())
    print([r for r in overlap if r["matches"]])


if __name__=="__main__":
    verify()
