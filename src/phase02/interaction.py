"""Last phase 02 check, specified in commit 0edd047. No fitted model sees task coefficients."""
from common import np, stats, write, errors
from functions import Basis
from numpy.polynomial import chebyshev as ch


def predictors(x,y,query):
    """y holds one or more training outputs on the same support (here noise variants)."""
    n,d = x.shape
    count = y.shape[2]
    up = np.linalg.pinv(x)
    proj = lambda r: r-x @ (up @ r)
    # Shared pointwise polynomial plus unrestricted linear mixing, as in hybrid.py.
    h = ch.chebvander(x,13).reshape(n,-1)
    basis = proj(h).reshape(-1,14)
    beta = np.linalg.pinv(basis,rcond=1e-9) @ proj(y.reshape(n,-1)).reshape(-1,count)
    w = up @ (y-h.reshape(n,d,14)@beta).reshape(n,-1)
    add = (query @ w).reshape(len(query),d,count) + ch.chebvander(query,13)@beta
    # Degree-two global kernel with intercept. Ridge fixed before test.
    k = (1+x@x.T/d)**2
    ridge = np.linalg.solve(k+1e-6*np.eye(n),y.reshape(n,-1))
    ker = (((1+query@x.T/d)**2) @ ridge).reshape(len(query),d,count)
    # Per-output product features: z_j z_k for all k. Remove duplicate T1 and T2 columns.
    # Residualize the linear block once to keep the solve small.
    terms = [0]+list(range(3,14))
    u, v = ch.chebvander(x,13)[:,:,terms],ch.chebvander(query,13)[:,:,terms]
    cross = np.empty_like(add)
    for j in range(d):
        features = np.hstack((x*x[:,j:j+1],u[:,j]))
        test = np.hstack((query*query[:,j:j+1],v[:,j]))
        c = np.linalg.lstsq(proj(features),proj(y[:,j]),rcond=1e-9)[0]
        cross[:,j] = query @ (up @ (y[:,j]-features@c)) + test @ c
    return {"additive":add,"kernel2":ker,"interaction":cross}


def run():
    b = Basis(64)
    rows, configs = [],[]
    for seed in (6101,6102,6103):
        rng = np.random.default_rng(seed)
        for task in range(4):
            alpha,beta,gamma,delta = rng.uniform([.4,1.,.2,.45],[.9,3.,.6,1.0])
            a,bias,c,off = rng.uniform([.25,-.26,-.7,-.26],[.7,.26,-.25,.26])
            configs.append(dict(seed=seed,task=task,alpha=alpha,beta=beta,gamma=gamma,
                                delta=delta,a=a,b=bias,c=c,d=off))
            # The target generator is isolated from predictors().
            t = rng.uniform(-1,1,257)
            w,mu,r,phi = rng.uniform(0,1,(4,256,1))
            def f(x):
                return .6*np.exp(-((1+2*w)*(x-.9*mu+.45))**2)+.26*np.sin((1+3*r)*x+phi)
            def target(u,v,s,kind):
                out = alpha*np.sin(beta*u)+gamma*v
                if kind=="local_cross": return out+delta*u*s
                if kind=="remote_cross": return out+delta*v*s
                return out
            # A grid mismatch breaks even identity reconstruction.
            np.testing.assert_allclose(b.decode(f(b.x), t), f(t), atol=1e-10)
            # Paired conditions share the task and input draws.
            z = rng.uniform(-1.,1.,(320,64))
            left,right = b.decode(z,a*b.x+bias),b.decode(z,c*b.x+off)
            for kind in ("additive","local_cross","remote_cross"):
                clean = target(z,left,right,kind)
                noisy = clean+.001*np.sqrt(np.mean(clean[:256]**2))*rng.normal(size=clean.shape)
                support = np.stack([clean,noisy],-1)
                truth = target(f(t),f(a*t+bias),f(c*t+off),kind)
                query = np.vstack((z[256:],f(b.x)))
                pred = predictors(z[:256],support[:256],query)
                for ix,noise in enumerate((0.,.001)):
                    mse = {key:np.mean((out[:64,:,ix]-support[256:,:,ix])**2)
                           for key,out in pred.items()}
                    choice = next(key for key in mse if mse[key] <= 1.01*min(mse.values())+1e-20)
                    for key,out in pred.items():
                        e = errors(b.decode(out[64:,:,ix],t),truth)
                        rows.append(dict(seed=seed,task=task,group=kind,model=key,noise=noise,
                                         val_mse=mse[key],chosen=int(key==choice),**stats(e)))
        print("finished",seed,flush=True)
    write("interaction",rows)
    write("interaction_tasks",configs)


if __name__ == "__main__":
    run()
