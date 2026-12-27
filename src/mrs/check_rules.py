"""Finite differences, one-step equality and Adam reference checks without benchmark labels."""
import numpy as np
from circuits import Kernel,Features
from rules16 import *
from dataclasses import asdict
import json


def validate():
    rng=np.random.default_rng(1699)
    a=rng.normal(size=(17,11))
    b=rng.normal(size=(7,11))
    a[:,0]*=30.
    a[:,1]=0.
    a[4]=a[2]
    Y=np.eye(3)[rng.integers(0,3,len(a))]
    g=Features.fit(a).gram(b)
    basis=Basis(g,Y)
    W=rng.normal(size=Y.shape)
    F=basis.Z@W+basis.mean
    maxerr=0.
    losses=[Loss(),CE,*grammar()[0]]
    for l in losses:
        truth=targets(Y,l)
        dr,v=residual(F,truth,l,True)
        for _ in range(8):
            direction=rng.normal(size=W.shape)
            delta=basis.Z@direction
            exact=float(np.sum(dr*delta))
            eps=2.e-6
            _,u=residual(F+eps*delta,truth,l,True)
            _,d=residual(F-eps*delta,truth,l,True)
            maxerr=max(maxerr,abs(exact-(u-d)/(2*eps)))
    assert maxerr<1.e-6
    p=rng.permutation(len(a))
    g2=Kernel(g.k[p][:,p],g.l[:,p])
    other=Basis(g2,Y[p])
    dishes=families()
    drift=0.
    for arm,rules in dishes.items():
        for r in rules:
            assert Rule.restore(json.loads(json.dumps(asdict(r))))==r
            v=basis.run(r)
            drift=max(drift,float(abs(v-other.run(r)).max()))
            assert np.isfinite(criterion(v,Y[:len(v)]))
            if r.update.kind=='closed':
                np.testing.assert_allclose(v,g.predict(Y,r.alpha),atol=1.e-8)
    assert drift<1.e-6,drift
    first=basis.run(Rule(Loss(),Update()),steps=1)
    np.testing.assert_allclose(first,g.predict(Y),atol=1.e-9)
    # Independent reference implementation of mean-preserving full-batch Adam.
    import torch
    torch.set_num_threads(1)
    z=torch.as_tensor(basis.Z)
    m=torch.as_tensor(basis.mean)
    w=torch.zeros(Y.shape,dtype=torch.double,requires_grad=True)
    t=torch.as_tensor(Y.argmax(1))
    opt=torch.optim.Adam([w],lr=.01)
    for k in range(STEPS):
        opt.zero_grad()
        loss=torch.nn.functional.cross_entropy(z@w+m,t,reduction='sum')+ALPHA*torch.sum(w*w)/2
        loss.backward()
        opt.step()
    ref=basis.Zv@w.detach().numpy()+basis.mean
    est=basis.run(Rule(CE,Update('adam',.01)))
    np.testing.assert_allclose(ref,est,atol=1.e-9)
    result=dict(directions=8*len(losses),max_fd=maxerr,programs=sum(map(len,dishes.values())),
                max_row_shift=drift,max_ref_adam=float(abs(ref-est).max()),
                max_exact=float(abs(first-g.predict(Y)).max()))
    print(result)
    return result


if __name__=='__main__':
    validate()
