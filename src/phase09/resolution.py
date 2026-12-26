from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/phase05"))
from bench import read,save,np,pd,torch,nn,F,SEEDS,OPS,source,split,tasks,time
from predict import SIG,NAMES,bootstrap

from itertools import product


def main():
    trials=read("07","trials")
    validation=read("05","data").set_index("dataset").validation
    rows=[]
    options=list(product(("stack","skip"),("sin","tanh","softplus")))
    for dataset,w in trials.groupby("dataset"):
        z=w.pivot(index="seed",columns=["arch","act"],values="accuracy")
        delta=z[options].to_numpy()-z[("shallow","relu")].to_numpy()[:,None]
        for i,k in enumerate(z.index):
            distances=abs(np.delete(delta,i,axis=0).mean(0))
            j=distances.argmin()
            errs=abs(delta[i])
            for tol in (.01,1):
                rows.append(dict(dataset=dataset,group=source(dataset),tolerance=tol,seed=k,
                                 arch=options[j][0],activation=options[j][1],target=z.loc[k,("shallow","relu")],
                                 step_pp=100/validation[dataset],selection_error=distances[j],error=errs[j],
                                 hit=int(errs[j]<=tol+1.e-7),random=np.mean(errs<=tol+1.e-7),
                                 oracle=int(min(errs)<=tol+1.e-7)))
    save("09","matching",rows)
    df=pd.DataFrame(rows)
    g=df.groupby(["group","tolerance"])[["error","hit","random","oracle"]].mean()
    summary=[]
    for t,u in g.groupby("tolerance"):
        gain,lo,hi=bootstrap(u.hit-u.random)
        summary.append(dict(tolerance=t,**u.mean().to_dict(),gain=gain,low=lo,high=hi))
    save("09","macro",summary)
    print(summary)
    print(df.step_pp.min(),df.step_pp.max(),df.groupby("tolerance").hit.sum())


if __name__=="__main__":
    main()
