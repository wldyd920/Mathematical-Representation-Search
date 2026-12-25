"""Exploratory follow-up on failed sin(4f) and high-frequency transfer.
Can a validation gate choose between nonlocal linear and local action models?
"""
from common import np, write, errors, stats
from functions import Basis, GRID, pair, value
from numpy.polynomial import chebyshev as ch


def labels(a, shifted):
    return {"sin4":np.sin(4*a), "abs":np.abs(a), "tanh3":np.tanh(3*a),
            "square":a*a, "cubic":a**3, "shift":shifted,
            "mixed":np.sin(3*a)+.4*shifted}


def design(a):
    # Estimate one common pointwise rule from all channels. No cross-products between nodes.
    return ch.chebvander(a,13)


def run():
    rows = []
    for n in (32,64,128):
        b = Basis(n)
        for seed in (211,223,227):
            rng = np.random.default_rng(seed)
            # Equal number of *scalar* labels at all resolutions, at least n independent inputs.
            train = 16384//n
            support = rng.uniform(-1,1,(train+4096//n,n))
            shifted = b.decode(support,.2-.6*b.x)
            ref = labels(support,shifted)
            P = design(support)
            reg = np.linalg.pinv(support[:train])
            local = np.linalg.pinv(P[:train].reshape(-1,14))
            joint = np.linalg.pinv(np.hstack((support[:train],support[:train]**2)))
            for noise in (0.,.001):
                for op,val in ref.items():
                    y = val+noise*np.sqrt(np.mean(val*val))*rng.normal(size=val.shape)
                    w1 = reg @ y[:train]
                    w2 = local @ y[:train].ravel()
                    w3 = joint @ y[:train]
                    def predict(x,basis):
                        return [x@w1,basis@w2,np.hstack((x,x**2))@w3]
                    valid = predict(support[train:],P[train:])
                    mse = np.array([np.mean((t-y[train:])**2) for t in valid])
                    chosen = int(np.flatnonzero(mse <= mse.min()*1.01+1e-20)[0])
                    for j,suite in enumerate(("new_family","oscillatory")):
                        f,_ = pair(suite,256,seed*100+j)
                        z = b.encode(f)
                        truth = labels(value(f,GRID),value(f,.2-.6*GRID))[op]
                        views = predict(z,design(z))
                        for k,name in enumerate(("global_linear","local_13","global_quadratic")):
                            rows.append(dict(dim=n,seed=seed,noise=noise,suite=suite,op=op,
                                             selected=int(k==chosen),method=name,valid_mse=mse[k],
                                             **stats(errors(b.decode(views[k]),truth))))
    write("routing",rows)


if __name__=="__main__":
    run()
