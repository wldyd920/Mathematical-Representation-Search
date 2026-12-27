"""Small independent numerical tests for stage 15. No benchmark data or labels."""
from signals import Signals,Budget,_regions,_matches,_thresholds
from circuits import *
import json
from time import perf_counter


def primitive_tests(rng):
    x=rng.normal(size=(3,1,19)).astype(np.float32)
    for d in [1,2]:
        w=rng.normal(size=(8,9)).astype(np.float32)
        z=np.pad(x[:,0],((0,0),(4*d,4*d)))
        f=np.stack([z[:,j:j+8*d+1:d] for j in range(19)],axis=1)@w.T
        H=_matches(x,w[None,:,:],np.array([d]),np.array([0]))
        expected=np.zeros((3,32))
        for a,b in enumerate(f):
            for j,row in enumerate(b):
                off=int(2*j>=len(b))*16
                expected[a,off+np.argmax(row)]+=max(0,row.max())
                expected[a,off+8+np.argmin(row)]+=1
        np.testing.assert_allclose(H,np.sqrt(expected),atol=2.e-6)
        q=np.array([[.3,.55]])
        t=_thresholds(x,w[:1],np.array([d]),np.array([0]),np.array([0]),q)
        np.testing.assert_allclose(t[0],np.quantile(f[0,:,0],q[0]),atol=2.e-6)
        p=_regions(x,w[:1],np.array([d]),np.array([0]),t)
        for i,u in enumerate(f[:,:,0]):
            for k,v in enumerate(t[0]):
                yes=u>v
                ix=np.flatnonzero(yes)
                longest=max(map(len,''.join('X' if a else '-' for a in yes).split('-')))
                a=[yes.mean(),longest/len(u),np.log1p(max(0,(u[ix]-v).mean())) if len(ix) else 0.,
                   (ix.mean()+.5)/len(u) if len(ix) else 0.]
                np.testing.assert_allclose(a,p[i,k*4:k*4+4],atol=4.e-6)


def verify():
    rng=np.random.default_rng(1509)
    primitive_tests(rng)
    for shape in [(1,10),(3,37),(12,100),(1,721)]:
        x=rng.normal(size=(23,*shape))
        x[:2]=1.
        Y=np.eye(3)[rng.integers(0,3,len(x))]
        v=rng.normal(size=(5,*shape))
        b=Signals().fit(x)
        a=b.transform(x)
        e=b.transform(v)
        desc,arr=b.arrays()
        again=Signals.restore(json.loads(json.dumps(desc)),arr)
        single=again.transform(v[1:2])
        for k in a:
            np.testing.assert_allclose(e[k][1:2],single[k],atol=1.e-7)
        g=banks(a,e)
        small=banks(a,single)
        seq,candidates=plans(g,Y)
        assert sorted(seq)==sorted(FAMILIES)
        for items in candidates.values():
            assert len(items)==len(set(items))==9
            for op in items:
                assert sorted(leaves(op))==sorted(FAMILIES)
                m=evaluate(op,g)
                assert np.linalg.eigvalsh(m.k).min()>-1.e-8
                np.testing.assert_allclose(m.k.mean(0),0.,atol=1.e-8)
                np.testing.assert_allclose(m.predict(Y)[1:2],evaluate(op,small).predict(Y),atol=1.e-8)
        print('verified',shape,{k:p.shape[1] for k,p in a.items()})
    A,B=(Features.fit(a[k]) for k in ['R','Q'])
    raw_train=B.train-g['R'].k@np.linalg.solve(g['R'].k+.5*np.eye(len(Y)),B.train)
    raw_val=B.apply(e['Q'])-g['R'].l@np.linalg.solve(g['R'].k+.5*np.eye(len(Y)),B.train)
    c=Kernel(raw_train@raw_train.T,raw_val@raw_train.T).center()
    t=innovation(g['R'],g['Q'])
    np.testing.assert_allclose(2*t.k-g['R'].k,c.k,atol=1.e-9)
    np.testing.assert_allclose(2*t.l-g['R'].l,c.l,atol=1.e-9)
    # Direct deletion against the same frozen feature matrix.
    e=loo(g['R'].k,Y)
    for j in [0,5,18]:
        rows=np.arange(len(Y))!=j
        f=A.train[rows]
        u=f-f.mean(0)
        m=Kernel(u@u.T,(A.train[j:j+1]-f.mean(0))@u.T)
        np.testing.assert_allclose(e[j],Y[j]-m.predict(Y[rows])[0],atol=1.e-9)
    print('primitive pools, explicit conditional features, PRESS and serialization passed')


if __name__=='__main__':
    verify()
