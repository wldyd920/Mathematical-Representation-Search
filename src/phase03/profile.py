"""Phase 03: shape, distribution, neighbourhood and labelled effect vectors."""
from data import KINDS
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score


def transform(kind,a,b):
    # Each fitted quantity uses the training block a exclusively.
    yield "raw",a,b
    if kind=="table":
        mean,std = a.mean(0),a.std(0)
        u,v = [(z-mean)/np.where(std>1e-9,std,1) for z in (a,b)]
        yield "zscore",u,v
        yield "asinh",np.arcsinh(u),np.arcsinh(v)
        yield "square",u*u,v*v
        yield "absolute",abs(u),abs(v)
        i,j = np.triu_indices(a.shape[1],1)
        yield "pair_product",u[:,i]*u[:,j],v[:,i]*v[:,j]
    elif kind=="sequence":
        def fft(x):
            return np.abs(np.fft.rfft(x,axis=1,norm="ortho"))
        def delta(x):
            return np.diff(x,axis=1)
        yield "difference",delta(a),delta(b)
        yield "smooth5",uniform_filter1d(a,5,axis=1),uniform_filter1d(b,5,axis=1)
        yield "spectrum",fft(a),fft(b)
        yield "diff_spectrum",fft(delta(a)),fft(delta(b))
        yield "lag_product",a[:,1:]*a[:,:-1],b[:,1:]*b[:,:-1]
    elif kind=="image":
        n = int(np.sqrt(a.shape[1]))
        u,v = [x.reshape(-1,n,n) for x in (a,b)]
        def flat(z):
            return z.reshape(len(z),-1)
        def pool(z):
            return flat(z.reshape(-1,n//2,2,n//2,2).mean((2,4)))
        def spectrum(z):
            return flat(abs(np.fft.rfft2(z,axes=(1,2),norm="ortho")))
        def prod(z):
            return np.hstack((flat(z[:,1:]*z[:,:-1]),flat(z[:,:,1:]*z[:,:,:-1])))
        yield "dx",flat(np.diff(u,axis=2)),flat(np.diff(v,axis=2))
        yield "dy",flat(np.diff(u,axis=1)),flat(np.diff(v,axis=1))
        yield "pool2",pool(u),pool(v)
        yield "spectrum",spectrum(u),spectrum(v)
        yield "neighbor_product",prod(u),prod(v)
    else:
        raise ValueError(kind)


def summary(x):
    flat = np.asarray(x,dtype=float).ravel()
    q = np.quantile(flat,[0,.1,.25,.5,.75,.9,1])
    return np.r_[flat.mean(),flat.std(),(flat==0).mean(),q]


def structure(kind,x):
    # Mean squared change relative to overall row-centred variance.
    if kind=="table":
        z = x-x.mean(0)
        norm = np.sqrt((z*z).sum(0))
        z = z/np.where(norm>1e-10,norm,1)
        off = abs((z.T @ z)[np.triu_indices(x.shape[1],1)])
        return np.r_[np.mean(off), np.quantile(off,.90),np.max(off)]
    den = np.mean((x-x.mean(1,keepdims=True))**2)
    def change(a,b):
        return np.mean((a-b)**2)/max(1e-14,2*den)
    if kind=="sequence":
        return np.array([change(x[:,lag:],x[:,:-lag]) for lag in (1,2,4)])
    n = int(np.sqrt(x.shape[1]))
    z = x.reshape(-1,n,n)
    return np.array([change(z[:,:,1:],z[:,:,:-1]),change(z[:,1:],z[:,:-1]),
                     change(z[:,1:,1:],z[:,:-1,:-1])])


def signal(x,y):
    # Average over class pairs; pair signal subtracts centroid estimation noise.
    # For sum_k ||mean_k-grand||² use the exact mean pair-distance identity.
    means,within,noise = [],[],[]
    for c in np.unique(y):
        z = x[y==c]
        if len(z)<2:
            raise ValueError("at least two observations per class needed")
        m = z.mean(0)
        v = np.sum((z-m)**2)/(len(z)-1)
        means.append(m)
        within.append(v)
        noise.append(v/len(z))
    k = len(means)
    dist = 2*np.sum((np.asarray(means)-np.mean(means,axis=0))**2)/(k-1)
    bias = 2*np.mean(noise)
    whole = dist-bias+2*np.mean(within)
    return np.array([(dist-bias)/max(1e-15,whole), dist/max(1e-15,whole)])


def predict_centroid(a,y,b):
    labels = np.unique(y)
    means = np.stack([a[y==c].mean(0) for c in labels])
    return labels[cdist(b,means,"sqeuclidean").argmin(1)]


def accuracy(a,y,b,t):
    return balanced_accuracy_score(t,predict_centroid(a,y,b))


def features(kind,x,y):
    # Small structure-aware profile independent of source ID and row order.
    return np.r_[summary(x), structure(kind,x),
                 [signal(a,y)[0] for _,a,_ in transform(kind,x,x[:1])]]
