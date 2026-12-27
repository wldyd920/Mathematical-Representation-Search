"""Channel and time-frequency features computed independently for each sequence."""
import numpy as np
from signals import line,safe


def symmetric_log(a):
    n,C=a.shape[:2]
    d=a.diagonal(axis1=1,axis2=2)
    energy=np.maximum(1.e-10,d.mean(1))
    eig,basis=np.linalg.eigh((a+a.transpose(0,2,1))*.5)
    g=np.log(.035+np.maximum(eig,0.)/energy[:,None])
    mat=(basis*g[:,None,:])@basis.transpose(0,2,1)
    i,j=np.triu_indices(C)
    return np.column_stack([np.log(energy),np.log(1.e-10+d),
                          mat[:,i,j]*np.where(i==j,1.,np.sqrt(2.))])


def spectrum(a,channels=24):
    """Shrinkage log covariances on raw, local and frequency-selective views."""
    z=safe(a[:,line(a.shape[1],channels)])
    n,c,t=z.shape
    u=z-z.mean(-1,keepdims=True)
    dev=np.sqrt((u*u).mean(-1))
    data=[z.mean(-1),dev,np.log(1.e-8+dev)]
    if c<=3:
        # Temporal delays create spatial coordinates even in one dimension.
        v=u
        for d in [0,1,2,4,8,16]:
            if d==0:
                stacks=[u]
            elif d*2<t:
                stacks.append(np.concatenate([np.repeat(u[:,:,:1],d,axis=2),u[:,:,:-d]],axis=-1))
        u=np.concatenate(stacks,axis=1)
    data.append(symmetric_log((u@u.transpose(0,2,1))/t))
    diff=np.diff(u,axis=2)
    data.append(symmetric_log((diff@diff.transpose(0,2,1))/(t-1)))
    f=np.fft.rfft(u,axis=-1,norm='ortho')[:,:,1:]
    # Short signals still have at least one bin per nonempty band.
    L=f.shape[2]
    edges=np.unique(np.rint(L*np.array([0,.04,.125,.25,.5,1.])).astype(int))
    for a,b in zip(edges[:-1],edges[1:]):
        h=f[...,a:b]
        C=(h@h.conj().transpose(0,2,1)).real/(b-a)
        data.append(symmetric_log(C))
    mag=np.abs(f[:,:c])**2
    for span in np.array_split(mag,min(16,L),axis=-1):
        data.append(np.log(1.e-10+span.mean(-1)))
    return safe(np.column_stack(data))
