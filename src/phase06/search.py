from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/phase05"))
from bench import read,save,np,pd,torch,nn,F,SEEDS,OPS,source,split,tasks,time
from predict import SIG,NAMES,bootstrap
from itertools import combinations
from scipy.spatial.distance import cdist
from functools import lru_cache

# Only candidate fingerprints enter the kernel.
Z=np.stack([SIG[k][2:] for k in NAMES])
Z=(Z-Z.mean(0))/(Z.std(0)+1e-9)
DIST=cdist(Z,Z)
K=np.exp(-.5*(DIST/np.median(DIST[DIST>0]))**2)


def propose(rule,history,actual,prior,rng):
    ids=np.array([i for i in range(12) if i not in history])
    if rule=="random" or (rule=="evolve" and len(history)<2):
        return rng.choice(ids)
    if rule in ("D","avg_rank"):
        return ids[np.argmax(prior[ids])]
    if not history:
        return 0
    if rule=="evolve":
        winner=history[np.argmax(actual)]
        return rng.choice(ids[np.argsort(DIST[winner,ids])[:3]])
    if rule=="diverse":
        return ids[DIST[ids][:,history].min(1).argmax()]
    mat=K[np.ix_(history,history)]+.15*np.eye(len(history))
    k=K[np.ix_(ids,history)]
    W=np.linalg.solve(mat,k.T).T
    p=prior if rule=="correct" else np.zeros(12)
    residual=np.array(actual)-actual[0]-p[history]
    mean=p[ids]+W@residual
    sd=np.sqrt(np.maximum(0.,1-(W*k).sum(1)))
    return ids[np.argmax(mean+2*sd)]


@lru_cache(None)
def subsets(n):
    return np.array(list(combinations(range(12),n)))


def run():
    rows,paths=[],[]
    data=read("05","predictions").query("steps==32")
    for dataset,df in data.groupby("dataset"):
        df=df.set_index("activation").loc[NAMES]
        y=df.accuracy.to_numpy()
        ms=df.ms.to_numpy()
        lim=4*ms.mean()
        assert max(ms)<lim
        for method in ("random","avg_rank","D","evolve","gp","diverse","correct"):
            prior=df["avg_rank" if method=="avg_rank" else "D"].to_numpy()
            repeat=128 if method in ("random","evolve") else 1
            trials=[]
            for seed in range(repeat):
                rng=np.random.default_rng(611+seed)
                seen,obs=[],[]
                start=time.perf_counter()
                for _ in range(12):
                    ix=propose(method,seen,obs,prior,rng)
                    seen.append(ix)
                    obs.append(y[ix])
                    if len(seen)>=6 and sum(ms[seen])>lim:
                        break
                took=(time.perf_counter()-start)*1000
                assert len(seen)==len(set(seen))
                spent=np.cumsum(ms[seen])
                allowed=np.count_nonzero(spent<=lim)
                regret=max(y)-np.maximum.accumulate(obs)
                trials.append([*regret[:6],regret[allowed-1],allowed,spent[allowed-1],took])
                if seed==0:
                    paths.append(dict(dataset=dataset,method=method,
                                      selected=" ".join(NAMES[i] for i in seen[:4]),limit_ms=lim))
            out=np.mean(trials,axis=0)
            if method=="random":
                out[:6]=[max(y)-y[subsets(i)].max(1).mean() for i in range(1,7)]
            rows.append(dict(dataset=dataset,group=source(dataset),method=method,
                             **{f"k{i+1}":a for i,a in enumerate(out[:6])},
                             timed=out[6],completed=out[7],spent_ms=out[8],replay_ms=out[9]))
    save("06","replay",rows)
    save("06","choices",paths)
    g=pd.DataFrame(rows).groupby(["group","method"]).mean(numeric_only=True)
    save("06","macro",g.groupby("method").mean().reset_index())
    comparisons=[]
    for key in ("k4","timed"):
        w=g[key].unstack()
        for method in w.columns:
            mean,lo,hi=bootstrap(w["random"]-w[method])
            comparisons.append(dict(metric=key,method=method,gain=mean,low=lo,high=hi))
    save("06","paired",comparisons)
    print(g.groupby("method").mean().round(3).to_string())
    print(pd.DataFrame(comparisons).query("metric=='k4' or method=='correct'"))


if __name__=="__main__":
    run()
