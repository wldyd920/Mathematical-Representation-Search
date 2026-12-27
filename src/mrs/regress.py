"""Data-efficient, group-weighted meta-regression with an exact pairwise ranking loss."""
import numpy as np
from scipy.linalg import solve
from scipy.stats import rankdata

DEPENDENCE = ('correlation','cka','mi','spectrum')
MAIN = ('data','structure','euclidean','behavior',*DEPENDENCE,'residual','interaction')
TARGETS = ('gain','rank','error','cost','absolute','single','press')


def columns(chunks):
    """Only fixed transforms here. All empirical scaling comes from the train sum of squares."""
    m = {k:v.astype(np.float32) for k,v in chunks.items()}
    # Allow length, scale, class count and signal roughness to affect the preferred operation.
    a = m['data'][...,[0,1,2,3,4,5,6]]
    a = a / np.array([5,2,5,2,1,1,1],np.float32)
    b = m['structure'][...,:13]
    # Differences from the current pair's sketch also interact with data scale.
    h = m['behavior'][...,[0,1,2,3,20,21,22,23]]
    m['interaction'] = (a[...,None]*np.concatenate([b,h],axis=-1)[...,None,:]).reshape(*a.shape[:-1],-1)
    return {k:np.clip(v,-25,25) for k,v in m.items()}


def design(blocks, names=MAIN):
    return np.concatenate([blocks[k] for k in names],axis=-1)


def relative(y):
    # (1/m) sum_j sign(y_i-y_j). Regressing centered predictions on this
    # vector solves the within-slate squared difference loss up to a constant.
    return (2*rankdata(y,axis=-1)-y.shape[-1]-1)/y.shape[-1]


def weight_groups(g):
    _,idx,n = np.unique(g,return_inverse=True,return_counts=True)
    w = 1/n[idx]
    return w/w.sum()


class Regression:
    """Sufficient statistics per task, with held-out subset and feature masks allowed."""
    def __init__(self,blocks,t,group):
        self.group = np.array(group)
        self.fields = {}
        i = 0
        for k,v in blocks.items():
            self.fields[k] = np.arange(i,i+v.shape[-1])
            i += v.shape[-1]
        n = len(self.group)
        self.S = np.empty((n,i+1,i+1),np.float64)
        self.B = np.empty((n,i+1,t.shape[-1]),np.float64)
        self.within = np.empty_like(self.S)
        self.pair = np.empty((n,i+1),np.float64)
        for j in range(n):
            z = design({k:v[j] for k,v in blocks.items()}, tuple(blocks))
            X = np.concatenate([z.astype(float),np.ones(z.shape[:-1]+(1,))],axis=-1)
            delta = X-X.mean(-2,keepdims=True)
            A = X.reshape(-1,i+1)
            H = delta.reshape(A.shape)
            Y = t[j].reshape(len(A),-1)
            self.S[j] = A.T@A/len(A)
            self.B[j] = A.T@Y/len(A)
            self.within[j] = H.T@H/len(A)
            self.pair[j] = H.T@Y[:,1]/len(A)

    def fit(self,tr,names=MAIN,ridge=.15,idx=None):
        tr = np.asarray(tr,int)
        w = weight_groups(self.group[tr])
        ix = np.r_[np.concatenate([self.fields[k] for k in names]),len(self.S[0])-1]
        if idx is not None:
            ix = ix[np.r_[idx,len(ix)-1]]
        def avg(t):
            # Avoid a large advanced-indexing copy for each diagnostic.
            z = np.zeros(t.shape[1:],dtype=float)
            for i,a in zip(tr,w):
                z += a*t[i]
            return z[ix]
        s = avg(self.S)[:,ix]
        b = avg(self.B)
        q = avg(self.within)[:,ix]
        v = avg(self.pair)
        var = np.maximum(1.e-5,np.diag(s)-s[-1]**2)
        pen = np.diag(var*ridge)
        pen[-1,-1] = 0
        coef = solve(s+pen,b,assume_a='pos',check_finite=False)
        # Regress score differences on pairwise wins with no independent intercept.
        coef[:-1,1] = solve((q+pen)[:-1,:-1],v[:-1],assume_a='pos',check_finite=False)
        coef[-1,1] = -s[-1,:-1]@coef[:-1,1]
        # Combined loss: delta-pp MSE plus centered pairwise sign MSE, sign target scaled to 4 pp.
        mix = solve(s+q+pen,b[:,0]+4*v,assume_a='pos',check_finite=False)
        return np.column_stack([coef,mix])


def scores(x,coef):
    s = (x.reshape(-1,x.shape[-1]) @ coef[:-1]+coef[-1]).reshape(x.shape[:-1]+(-1,))
    out = {k:s[...,j] for j,k in enumerate(TARGETS)}
    out['joint'] = s[...,-1]
    out['economic'] = s[...,-1]-.15*out['cost']
    return out


def verify_ranking():
    a = np.array([[2.,1.,5.,1.],[2.,2.,2.,2.]])
    t = np.sign(a[...,None]-a[:,None,:])
    np.testing.assert_allclose(t.mean(-1),relative(a))
    for x in (np.zeros_like(a), a*2., np.arange(8.).reshape(2,4)):
        full = ((x[...,None]-x[:,None,:]-t)**2).mean(-1).mean(-1)
        compact = 2*((x-x.mean(-1,keepdims=True)-relative(a))**2).mean(1)
        const = (t*t).mean((1,2))-2*(relative(a)**2).mean(-1)
        np.testing.assert_allclose(full,compact+const)
