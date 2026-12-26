from network import *
from itertools import combinations


def select(y):
    champion=int(y[:,0].argmax())
    three=[(a,0) for a in range(3)]
    return dict(formula=[(0,b) for b in range(4)],
                structure=three+[(champion,2)],
                mixed=[(0,0),(1,2),(2,3),(0,1)],
                six=three+[(champion,b) for b in (1,2,3)])


def main():
    t=read("07","trials")
    order=pd.MultiIndex.from_product([ARCH,ACTS])
    records,labels,interaction=[],[],[]
    for name,task in t.groupby("dataset"):
        g=task.groupby(["arch","act"]).mean(numeric_only=True).loc[order]
        y=g.accuracy.values.reshape(3,4)
        best=y.max()
        for key,pairs in select(y).items():
            ix=[a*4+b for a,b in pairs]
            score=g.iloc[ix].accuracy.values
            j=ix[score.argmax()]
            records.append(dict(dataset=name,group=source(name),method=key,accuracy=score.max(),
                                gap=best-score.max(),ms=g.iloc[ix].ms.sum(),kib=g.weight_kib.iloc[j]))
            labels.append(dict(dataset=name,method=key,arch=order[j][0],act=order[j][1],accuracy=score.max()))
        random_best=np.mean([max(s) for s in combinations(y.ravel(),4)])
        records.append(dict(dataset=name,group=source(name),method="random",accuracy=random_best,
                            gap=best-random_best,ms=g.ms.mean()*4,kib=np.nan))
        interaction.append(dict(dataset=name,group=source(name),oracle=best,
                                best_shallow=y[0].max(),best_deep=y[1:].max(),
                                same_best=int((np.min(y-y.max(1,keepdims=True),axis=0)>=-1e-7).any()),
                                skip_vs_stack=y[2].mean()-y[1].mean()))
    save("07","interactions",interaction)
    save("07","choices",labels)
    save("07","comparison",records)
    z=pd.DataFrame(records).groupby(["group","method"]).mean(numeric_only=True)
    macro=z.groupby("method").mean().reset_index()
    save("07","macro",macro)
    w=z.gap.unstack()
    tests=[]
    for method in ("structure","mixed","six","random"):
        d=w.formula-w[method]
        mean,lo,hi=bootstrap(d)
        tests.append(dict(method=method,gain=mean,low=lo,high=hi,win=sum(d>1e-6),loss=sum(d< -1e-6)))
    save("07","paired",tests)
    print(macro.to_string(index=False),pd.DataFrame(tests),sum(x["same_best"] for x in interaction))


if __name__=="__main__":
    main()
