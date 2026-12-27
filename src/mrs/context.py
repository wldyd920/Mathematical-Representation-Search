"""Training-only task, expression, approximate behavior, overlap and residual covariates."""
from tasks import np, internal, NAMES, CACHE, DEVELOPMENT, time, digest
from effects import path, PAIRS, OPTIONS, SEEDS, ridge
from library import summary_proxies, sample, limit_channels, sketch
from scipy.stats import rankdata
from scipy.linalg import eigvalsh

DATA = CACHE/'context-v1'
DATA.mkdir(exist_ok=True)
# Composition attributes, not learned from the validation outcomes. Each row
# has raw, unit normalization, temporal diff, integral, blocks, spectral,
# local filter, lag, covariance, nonlinear, joint channels, depth, branch count.
OPS = np.array([
 [1,0,0,0,0,0,0,0,0,0,0,1,1], # aligned
 [0,1,1,0,0,0,0,0,0,0,0,2,2], # standard
 [1,1,0,1,0,0,0,0,0,0,0,2,2],
 [1,0,0,0,1,0,0,0,1,1,1,2,2],
 [1,1,1,0,0,1,0,0,0,1,0,3,3],
 [1,0,1,0,1,1,1,0,0,1,0,3,2],
 [1,0,1,1,0,0,0,1,1,1,1,3,3],
 [0,1,1,0,0,0,1,0,1,1,1,4,3],
 [1,1,1,1,0,0,0,0,1,1,1,4,3],
 [0,1,0,0,1,0,1,0,0,1,0,4,1],
 [0,1,1,0,1,0,1,0,0,1,0,5,1],
 [0,1,0,0,1,1,0,0,0,1,1,3,3]],float)
OPS[:,-2:] /= [5,3]


def geometry(points):
    # Fixed radial encoding, compared at identical coordinates.
    a = points / np.maximum(1e-10,np.linalg.norm(points,axis=1,keepdims=True))
    a *= (.15+.72*points[:,-2,None])
    sq = np.sum((a[:,None]-a[None,:])**2,axis=-1)
    u = 1.-np.sum(a*a,axis=1)
    return np.sqrt(sq),np.arccosh(1+2*sq/np.outer(u,u))


def scale(x):
    return x / np.maximum(1.e-10,np.linalg.norm(x,axis=-1,keepdims=True))


def approx(x,Y):
    idx = sample(Y,80)
    z = limit_channels(x[idx],10)
    if z.shape[-1]>384:
        z = z[:,:,np.linspace(0,z.shape[-1]-1,384,dtype=int)]
    return z,idx


def kernels(arrays):
    grams = []
    for x in arrays:
        f = x.reshape(len(x),-1).astype(float)
        f = (f-f.mean(0))/np.maximum(1.e-12,f.std(0))
        g = f@f.T/f.shape[-1]
        g = g-g.mean(0)-g.mean(1)[:,None]+g.mean()
        grams.append(g)
    return np.stack(grams)


def dep(g):
    """Pearson similarity, linear CKA, rank-binned NMI and spectral cosine."""
    n = g.shape[-1]
    t = np.triu_indices(n,1)
    u = g[:,t[0],t[1]]
    corr = scale(u-u.mean(1,keepdims=True))
    cka = scale(g.reshape(len(g),-1))
    a = np.clip(((rankdata(u,axis=1,method='average')-.5)*4/u.shape[1]).astype(int),0,3)
    hot = np.eye(4)[a].transpose(0,2,1)
    m = hot.mean(2)
    j = (hot[:,None]@hot.transpose(0,2,1)[None])/a.shape[-1]
    den = m[:,None,:,None]*m[None,:,None,:]
    h = -(m*np.log(np.maximum(1.e-12,m))).sum(1)
    mi = (j*np.log(np.maximum(1e-12,j)/np.maximum(1e-12,den))).sum((2,3))
    nmi = mi/np.maximum(1e-10,np.sqrt(np.outer(h,h)))
    ev = scale(np.maximum(0,np.array([eigvalsh(k,check_finite=False) for k in g])))
    return [corr@corr.T,cka@cka.T,nmi,ev@ev.T]


def relation(rows,grams,idx,Y,pa,ids):
    """Residuals only from the already selected pair. No candidate residuals."""
    v = Y[idx]
    res = rows[:,idx,:]
    err = (v-res).argmax(-1)!=v.argmax(-1)
    h = res-res.mean(1,keepdims=True)
    r = h@h.transpose(0,2,1)
    y = v-v.mean(0)
    gram_y = y@y.T
    n = len(idx)
    flatten = lambda a:a.reshape(len(a),-1)
    gg = scale(flatten(grams))
    flat = flatten(r)
    centered = scale(flat)@gg.T
    t = np.triu_indices(n,1)
    off = r[:,t[0],t[1]]
    q = grams[:,t[0],t[1]]
    offrel = scale(off-off.mean(1,keepdims=True)) @ scale(q-q.mean(1,keepdims=True)).T
    # Residual-label cross moment gives the sign of the first-order correction.
    w = h@y.T
    cross = (scale(flatten(w))@gg.T)
    train = (scale(flatten(gram_y[None]))@gg.T)[0]
    diff = centered-train[None]
    shape = tuple(ids.shape)
    val = np.stack([np.mean(res**2,axis=(1,2)),err.mean(1),np.mean(np.abs(res),axis=(1,2))],axis=-1)
    return np.concatenate([np.stack([np.take_along_axis(a,ids,axis=1)
                      for a in (centered,offrel,cross,diff)],axis=-1),
                      np.broadcast_to(val[:,None],shape+(val.shape[-1],))],axis=-1)


def describe(x,Y,rows,pairs=None,options=None,info=None,grams=None,ops=None):
    pairs = np.asarray(PAIRS if pairs is None else pairs)
    options = OPTIONS if options is None else np.asarray(options)
    info = sketch(x,Y,case_aligned=True) if info is None else info
    ops = OPS if ops is None else ops
    z,idx = approx(x,Y)
    grams = kernels(summary_proxies(z,case_aligned=True)) if grams is None else grams
    i,j = pairs.T
    a = options
    s = a.shape
    def broadcast(x):
        return np.broadcast_to(x[:,None,:],s+(x.shape[1],))
    def rel(m):
        left,right = m[i[:,None],a],m[j[:,None],a]
        return np.stack([.5*(left+right),np.maximum(left,right),
                         np.broadcast_to(m[i,j,None],s)],axis=-1)
    out = {}
    out['data'] = np.broadcast_to(info[0,:9],s+(9,))
    out['structure'] = np.concatenate([ops[a],broadcast(ops[pairs].mean(1)),
                                       ops[a]*broadcast(ops[pairs].max(1))],axis=-1)
    out['id'] = np.concatenate([np.eye(len(ops))[a],broadcast(np.eye(len(ops))[pairs].sum(1))],axis=-1)
    for k,m in zip(['euclidean','poincare'],geometry(ops)):
        out[k] = rel(m)
    v = info[:,-10:]
    vp = broadcast(v[pairs].max(1))
    out['behavior'] = np.concatenate([v[a],vp,v[a]-vp],axis=-1)
    for k,m in zip(['correlation','cka','mi','spectrum'],dep(grams)):
        out[k] = rel(m)
    out['residual'] = relation(rows,grams,idx,Y,pairs,a)
    for k,v in out.items():
        if not np.isfinite(v).all():
            raise ValueError('invalid '+k)
    return out


def tile(d,seed):
    with np.load(path(d,seed),allow_pickle=False) as a:
        x,Y,v,t,meta = internal(d,seed)
        assert digest(x)==a['xhash'] and digest(Y)==a['ytrain']
        data = describe(x,Y,a['risk'][12:])
        chunk = DATA/f'{d}_{seed}.npz'
        with chunk.with_suffix('.part').open('wb') as f:
            np.savez(f,**{k:v.astype(np.float32) for k,v in data.items()})
        chunk.with_suffix('.part').replace(chunk)


if __name__=='__main__':
    for i,d in enumerate(DEVELOPMENT):
        for seed in SEEDS:
            if not path(d,seed).is_file():
                raise FileNotFoundError(d+' teacher outcomes not yet present')
            if not (DATA/f'{d}_{seed}.npz').exists():
                tile(d,seed)
        print(i+1,d,flush=True)
