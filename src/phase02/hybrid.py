"""Additional operator experiment. Fit a shared scalar response plus cross-node mixing.
The fit sees only demonstration inputs and outputs. New seeds, equations and controls.
"""
from common import np, write, stats, errors
from functions import Basis, value, pair, GRID
from numpy.polynomial import chebyshev as ch


def representations(x):
    knots = np.linspace(-1,1,33)
    return {"poly":ch.chebvander(x,13),
            "spline":np.maximum(1-16*np.abs(x[:,:,None]-knots),0)}


class Design:
    """Partial out the input matrix before estimating the common pointwise term."""
    def __init__(self,z):
        self.n = z.shape[1]
        self.fit = np.linalg.pinv(z)
        self.local = {}
        self.joint = {}
        self.lifts = representations(z)
        for name,h in self.lifts.items():
            orig = h.reshape(-1,h.shape[-1])
            self.local[name] = np.linalg.pinv(orig,rcond=1e-9)
            projected = z @ (self.fit @ h.reshape(len(z),-1))
            residual = orig-projected.reshape(orig.shape)
            # The purely linear response can be represented by either component.
            self.joint[name] = np.linalg.pinv(residual,rcond=1e-9)

    def learn(self,y):
        W = self.fit @ y
        models = {"linear":(W,None,None)}
        for key,h in self.lifts.items():
            models[key] = (0.,self.local[key] @ y.ravel(),key)
            coeff = self.joint[key] @ y.ravel()
            models["joint_"+key] = (self.fit @ (y-h@coeff),coeff,key)
        return models


def estimate(models,z):
    feats = representations(z)
    return {name: (z@w if isinstance(w,np.ndarray) else 0.)
            + (feats[key]@beta if key else 0.) for name,(w,beta,key) in models.items()}


def tasks(u,v):
    return {"abs":np.abs(u), "mixed":np.sin(3*u)+.4*v,
            "shift":v,"sin4":np.sin(4*u),
            "new_smooth":.33*v+np.tanh(2.1*u-.25),
            "new_kink":.23*v+np.abs(u-.17),
            "new_interaction":u*v}


def run():
    results = []
    for dim in (32,64,128):
        b = Basis(dim)
        for seed in (480,481,482):
            rng = np.random.default_rng(seed)
            x = rng.uniform(-1,1,(320,dim))
            design = Design(x[:256])
            # Synthetic examples are interpolating polynomials; task labels alone enter fit.
            labels = tasks(x,b.decode(x,.2-.6*b.x))
            tests = {}
            for j,name in enumerate(("new_family","oscillatory")):
                f,_ = pair(name,256,100*seed+j)
                tests[name] = b.encode(f),tasks(value(f,GRID),value(f,.2-.6*GRID))
            for noise in (0.,.001):
                for task,t in labels.items():
                    y = t+noise*rng.normal(size=t.shape)*np.sqrt(np.mean(t**2))
                    models = design.learn(y[:256])
                    validation = estimate(models,x[256:])
                    mse = {k:np.mean((v-y[256:])**2) for k,v in validation.items()}
                    # Simpler model wins numerical ties. Select without any test label.
                    def choose(keys):
                        best = min(mse[k] for k in keys)
                        return next(k for k in keys if mse[k] <= best*1.01+1e-20)
                    baseline = choose(["linear","poly","spline"])
                    joint = choose(list(models))
                    for suite,(z,truth) in tests.items():
                        for method,out in estimate(models,z).items():
                            results.append(dict(seed=seed,dim=dim,op=task,noise=noise,suite=suite,
                                                method=method,baseline=int(method==baseline),
                                                selected=int(method==joint),validation_mse=mse[method],
                                                **stats(errors(b.decode(out),truth[task]))))
        print("completed",dim,flush=True)
    write("hybrid",results)


if __name__=="__main__":
    run()
