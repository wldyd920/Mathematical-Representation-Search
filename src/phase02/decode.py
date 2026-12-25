"""Inverse in a small grammar; external Nguyen audit; not symbolic regression scores."""
from common import np, write, errors, stats
from grammar import ATOMS, PARTS, atom, numeric, groups
from functions import Basis
from numpy.polynomial import chebyshev as ch
from scipy.spatial.distance import cdist


def bank(x):
    return np.stack([atom((f,w,"x"),x,x) for f,w in ATOMS])


def inverse(z, x, y, atom_count):
    """Remove the intercept and scale before atom matching. Solve all weights jointly."""
    ids = []
    for arg,obs in ((x[:8],z[:,:8]),(y[8:16],z[:,8:16])):
        def center(a):
            r = a-a.mean(1,keepdims=True)
            return r / np.maximum(1e-15,np.linalg.norm(r,axis=1,keepdims=True))
        ids.append(cdist(center(obs),center(bank(arg)[:atom_count])).argmin(1))
    u,v = bank(x)[ids[0]],bank(y)[ids[1]]
    design = np.stack([u,v,u*v],axis=-1)
    w = np.linalg.pinv(design) @ z[:,:,None]
    return np.c_[ids[0],ids[1],np.clip(np.rint(w[:,:,0]),1,4)].astype(int)


def naive(z, x, y, atom_count):
    # Negative control: assumes all atoms vanish at 0. Cosine violates that assumption.
    rx,ry = [],[]
    for arg,signal in ((x[:8],z[:,:8]),(y[8:16],z[:,8:16])):
        library = (bank(arg)[:atom_count,None,:]*np.arange(1,5)[None,:,None]).reshape(-1,8)
        k = cdist(signal,library).argmin(1)
        rx.append(k//4)
        ry.append(k%4+1)
    u,v = bank(x[16:])[rx[0]],bank(y[16:])[rx[1]]
    resid = z[:,16:]-ry[0][:,None]*u-ry[1][:,None]*v
    co = (resid*(u*v)).sum(1)/np.maximum(1e-14,((u*v)**2).sum(1))
    return np.stack([*rx,*ry,np.clip(np.rint(co),1,4)],1).astype(int)


def grammar_inverse():
    rng = np.random.default_rng(1420)
    data = groups()
    x,y = rng.uniform(-1,1,(2,24))
    y[:8] = 0
    x[8:16] = 0
    xx,yy = rng.uniform(-1,1,(2,271))
    rows = []
    for name in ("id","ood"):
        t = data[PARTS[name]]
        # The latent for each result is constructed by multiplying and adding cached atoms.
        U,V = bank(x)[t[:,0]],bank(y)[t[:,1]]
        z = t[:,2,None]*U+t[:,3,None]*V+t[:,4,None]*U*V
        exact = numeric(t,xx,yy)[:,0]
        for available in (21,26):
            for noise in (0.,.001,.01,.05):
                noisy = z+noise*np.sqrt(np.mean(z*z,axis=1,keepdims=True))*rng.normal(size=z.shape)
                for fn in [naive,inverse]:
                    recovered = fn(noisy,x,y,available)
                    matches = np.all(t==recovered,axis=1)
                    e = errors(numeric(recovered,xx,yy)[:,0],exact)
                    rows.append(dict(split=name,method=fn.__name__,atom_count=available,noise=noise,
                                     exact_rate=matches.mean(),count=matches.sum(),**stats(e)))
    write("reconstruction",rows)


# Formula definitions and intervals follow the DSO benchmark list. Independent evaluation.
def nguyen():
    for i in range(1,5):
        yield i,1,(-1,1),lambda x,i=i:sum(x**k for k in range(1,i+3))
    yield 5,1,(-1,1),lambda x:np.sin(x*x)*np.cos(x)-1
    yield 6,1,(-1,1),lambda x:np.sin(x)+np.sin(x+x*x)
    yield 7,1,(0,2),lambda x:np.log1p(x)+np.log1p(x*x)
    yield 8,1,(0,4),np.sqrt
    yield 9,2,(0,1),lambda x,y:np.sin(x)+np.sin(y*y)
    yield 10,2,(0,1),lambda x,y:2*np.sin(x)*np.cos(y)
    yield 11,2,(0,1),lambda x,y:x**y
    yield 12,2,(0,1),lambda x,y:x**4-x**3+y*y/2-y


def external():
    results = []
    for i,dim,(lo,hi),fn in nguyen():
        scale = lambda u:lo+.5*(u+1)*(hi-lo)
        pts = np.random.default_rng(50+i).uniform(-1,1,(dim,4096))
        truth = fn(*scale(pts))
        for n in (8,16,32,64):
            b = Basis(n)
            if dim==1:
                pred = b.decode(fn(scale(b.x)),pts[0])
            else:
                V = scale(b.x)
                c = b.inv @ fn(V[:,None],V[None,:]) @ b.inv.T
                pred = np.sum((ch.chebvander(pts[0],n-1) @ c)*ch.chebvander(pts[1],n-1),axis=1)
            results.append(dict(case=i,variables=dim,order=n,scalars=n**dim,
                                nrmse=errors(pred,truth),max_abs=np.max(abs(pred-truth))))
    write("nguyen",results)


if __name__ == "__main__":
    grammar_inverse()
    external()
