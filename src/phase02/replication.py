"""Fresh functions, randomized independent outer phases and complete pipeline timing.
A deferred code stores sampled values for ten outer maps, not their original formulas.
"""
from common import write, np, timing, stats, errors, SEEDS
from functions import value, Basis, pair
from decode import inverse, bank
from grammar import groups
from itertools import product


def repeat_composition():
    n = 128
    summary, detailed = [], []
    for mode,amp,w in [("contraction",.8,1.05),("growth",.96,2.3),("stronger",.92,3.6)]:
        for seed in (635,829,346):
            rng = np.random.default_rng(seed)
            f,_ = pair("new_family",n,seed+1200)
            phases = rng.uniform(-.21,.21,(10,n,1))
            coords = rng.uniform(-1,1,257)

            def direct(y):
                for offset in phases:
                    y = amp*np.sin(w*y+offset)
                return y

            target = direct(value(f,coords))
            def paths(m):
                total = 32+10*m
                small,outer,full = Basis(32),Basis(m),Basis(total)
                def flat():
                    return full.decode(direct(full.encode(f)),coords)
                def later():
                    x = small.decode(small.encode(f),coords)
                    coeff = amp*np.sin(w*outer.x+phases)
                    # Per-map polynomial evaluation at the current inner outputs.
                    for z in coeff:
                        x = outer.compose(z,x)
                    return x
                def original():
                    return direct(value(f,coords))
                return {"source":original,"flat":flat,"deferred":later}

            for m in (8,12):
                for key,fn in paths(m).items():
                    e = errors(fn(),target)
                    sec = timing(fn,loops=1,repeat=5)
                    summary.append(dict(mode=mode,seed=seed,m=m,method=key,
                                        full_pipeline_ms=1000*sec,**stats(e)))
                    for j in range(n):
                        detailed.append(dict(mode=mode,seed=seed,m=m,method=key,index=j,nrmse=e[j]))
    write("replication",summary)
    write("paired",detailed)


def repeats_inverse():
    # Test on the entire unused part of the 26 x 26 x 4^3 finite grammar.
    seen = set(map(tuple,groups()))
    examples = np.array([r for r in product(range(26),range(26),range(1,5),range(1,5),range(1,5))
                         if r not in seen])
    out = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed+131)
        x,y = rng.uniform(-1,1,(2,24))
        x[8:16] = 0.
        y[:8] = 0.
        u,v = bank(x)[examples[:,0]],bank(y)[examples[:,1]]
        z = examples[:,2,None]*u+examples[:,3,None]*v+examples[:,4,None]*u*v
        eps = np.sqrt(np.mean(z*z,axis=1,keepdims=True))*rng.normal(size=z.shape)
        for noise in (0.,.001,.01,.05):
            correct = np.all(inverse(z+noise*eps,x,y,26)==examples,axis=1)
            out.append(dict(seed=seed,noise=noise,count=correct.sum(),total=len(z),rate=correct.mean()))
    write("inverse_audit",out)


if __name__=="__main__":
    repeat_composition()
    repeats_inverse()
