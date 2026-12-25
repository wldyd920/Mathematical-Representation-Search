"""Identify an operator's feature order using only input-output demonstrations.
A small conditional decoder. The action is specified through a support set, not an ID.
"""
from common import np, write, stats, errors
from functions import Basis, value, pair, GRID
from identify import demos, analytic


def family(z):
    return [np.hstack([z**p for p in range(1,k+1)]) for k in (1,2,3)]


def run():
    b = Basis(32)
    rows = []
    for seed in (8103,8104,8105):
        rng = np.random.default_rng(seed)
        x,lab = demos(160,b,rng,"random_basis")
        lab["sin4"] = np.sin(4*x)
        bases = family(x)
        coeff = [np.linalg.pinv(a[:128]) for a in bases]
        for noise in (0.,.001):
            for op,t in lab.items():
                target = t+noise*np.sqrt(np.mean(t*t))*rng.standard_normal(t.shape)
                fitted = [a @ target[:128] for a in coeff]
                mse = np.array([np.mean((h[128:] @ w-target[128:])**2)
                                for h,w in zip(bases,fitted)])
                # Lowest order within 1% of best validation MSE. Numeric floor for ties.
                chosen = np.flatnonzero(mse <= mse.min()*1.01+1e-20)[0]
                for name,s in (("new_family",1),("oscillatory",2)):
                    f,_ = pair(name,256,seed*11+s)
                    query = family(b.encode(f))
                    truth = analytic(f,GRID)
                    truth["sin4"] = np.sin(4*value(f,GRID))
                    for i in range(3):
                        y = b.decode(query[i] @ fitted[i])
                        rows.append(dict(seed=seed,op=op,noise=noise,degree=i+1,
                                         selected=int(chosen==i),suite=name,validation_mse=mse[i],
                                         **stats(errors(y,truth[op]))))
    write("selection",rows)


if __name__ == "__main__":
    run()
