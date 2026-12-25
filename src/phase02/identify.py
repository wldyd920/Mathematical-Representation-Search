"""Can we reconstruct unseen linear/nonlinear operators from function demonstrations?
All fitted weights are solved from demonstrations, never from evaluation targets.
"""
from common import np, write, errors, stats
from functions import Basis, GRID, pair, value
from numpy.polynomial import chebyshev as ch


def apply_tasks(a, shifted, derivative, integral):
    return dict(D=derivative, reflect=shifted,
                blend=.31*derivative+.44*shifted-.25*integral,
                quadratic=.6*a*a+.4*shifted, cubic=a**3)


def analytic(f,x):
    return apply_tasks(value(f,x), value(f,.2-.6*x), value(f,x,"D"), value(f,x,"I"))


def demos(n, b, rng, sampling):
    m = len(b.x)
    if sampling == 'smooth':
        f,_ = pair("train",n,int(rng.integers(1000000)))
        return b.encode(f), analytic(f,b.x)
    if sampling == 'orthogonal':
        # Signed pairs isolate linear and even terms. Nodal delta functions
        # are interpreted as their interpolating polynomials.
        design = np.vstack((np.eye(m),-np.eye(m)))
        z = np.tile(design,(int(np.ceil(n/(2*m))),1))[:n]
        c = z @ b.inv.T
    else:
        c = rng.normal(size=(n,m))/np.sqrt(m)
        z = c @ b.v.T
    d = ch.chebder(c,axis=1) @ b.v[:,:-1].T
    i = ch.chebint(c,axis=1,lbnd=0) @ ch.chebvander(b.x,m).T
    shifted = c @ ch.chebvander(.2-.6*b.x,m-1).T
    return z,apply_tasks(z,shifted,d,i)


def run():
    b = Basis(32)
    rows = []
    for seed in (771,772,773):
        cases = {}
        for i,s in enumerate(["new_family","oscillatory"]):
            f,_ = pair(s,256,seed*10+i)
            z = b.encode(f)
            cases[s] = (z,analytic(f,GRID))
        for j,sampling in enumerate(["smooth","random_basis","orthogonal"]):
            rng = np.random.default_rng(92*seed+j)
            z,labels = demos(128,b,rng,sampling)
            noise_matrices = {op:rng.normal(size=t.shape) for op,t in labels.items()}
            for n in (16,32,64,128):
                for lift in ("linear","quadratic"):
                    def phi(x):
                        return np.hstack((x,x*x)) if lift=="quadratic" else x
                    design = phi(z[:n])
                    inv = np.linalg.pinv(design,rcond=1e-8)
                    sv = np.linalg.svd(design,compute_uv=False)
                    rank = int(np.sum(sv>sv[0]*1e-8))
                    for noise in (0.,.001):
                        for op,t in labels.items():
                            # Add noise at a fraction of the global demo output RMS.
                            y = t[:n] + noise*noise_matrices[op][:n]*np.sqrt(np.mean(t[:n]**2))
                            weight = inv @ y
                            for suite,(query,truth) in cases.items():
                                pred = b.decode(phi(query) @ weight)
                                rows.append(dict(seed=seed,suite=suite,sampling=sampling,demos=n,
                                                 lift=lift,noise=noise,op=op,rank=rank,
                                                 **stats(errors(pred,truth[op]))))
    write("unseen_operators",rows)


if __name__ == "__main__":
    run()
