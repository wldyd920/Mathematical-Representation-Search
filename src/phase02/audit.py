"""Bounded two-step program search and independent sanity checks."""
from common import np, stats, errors, timing, write
from functions import pair, value, GRID, Basis, SUITES
from grammar import atom, numeric, groups, compute, trees
import tracemalloc
import gc


def programs(x,y):
    # Eight base expressions and three final operations; return all 24 candidates.
    u = np.stack((x,y,x+y,x-y,y-x,x*y,x*x,y*y),axis=1)
    return np.concatenate([u,np.sin(u),np.exp(.5*u)-1],axis=1)


def search():
    rows = []
    for i,name in enumerate(SUITES):
        f,g = pair(name,384,2703+i)
        idx = np.arange(384)
        target = np.random.default_rng(124+i).permutation(idx % 24)
        # Observe only 13 probes of the desired output. Independent assessment on GRID.
        x = np.random.default_rng(129+i).uniform(-1,1,13)
        y = programs(value(f,x),value(g,x))[idx,target]
        ground = programs(value(f,GRID),value(g,GRID))
        for n in (16,32,64):
            b = Basis(n)
            z,q = b.encode(f),b.encode(g)
            def select(p):
                return np.mean((p-y[:,None])**2,axis=2).argmin(1)
            p = programs(z,q)
            chosen = select(b.decode(p,x))
            direct = select(programs(value(f,x),value(g,x)))
            exact = ground[idx,target]
            err = errors(ground[idx,chosen],exact)
            rows.append(dict(suite=name,dim=n,program_hits=np.mean(chosen==target),
                             direct_hits=np.mean(direct==target), **stats(err)))
    write("search",rows)


def memory():
    rows = []
    for n in (16,4096):
        x = np.linspace(-1,1,n)
        y = np.sin(x)
        for form in (0,1,2):
            expr = [trees(row)[form] for row in groups()[:100]]
            for cache in (False,True):
                gc.collect()
                tracemalloc.start()
                for t in expr:
                    compute(t,x,y,cache)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                rows.append(dict(points=n,form=form,shared=int(cache),traced_peak_bytes=peak))
    write("memory",rows)


def tests():
    coords = np.linspace(-.95,.95,37)
    for i,case in enumerate(SUITES):
        f,_ = pair(case,32,800+i)
        eps = 1e-6
        for op,base in [("D","value"),("value","I")]:
            fd = (value(f,coords+eps,base)-value(f,coords-eps,base))/(2*eps)
            np.testing.assert_allclose(fd,value(f,coords,op),atol=1e-7,rtol=1e-7)
    b = Basis(32)
    for deg in (0,1,2,4,15):
        x = b.x
        np.testing.assert_allclose(b.decode(x**deg), GRID**deg,atol=1e-10)
        np.testing.assert_allclose((x**deg) @ b.d, deg*x**max(0,deg-1),atol=1e-9)
        np.testing.assert_allclose((x**deg) @ b.i,x**(deg+1)/(deg+1),atol=1e-11)
    aa = groups()[::30]
    r = numeric(aa,coords,coords)
    for j in range(2):
        h = np.zeros(2)
        h[j] = 1e-6
        diff = (numeric(aa,coords+h[0],coords+h[1])-numeric(aa,coords-h[0],coords-h[1]))/2e-6
        for left,right in ((0,1+j),(1+j,3+j),(2-j,5)):
            np.testing.assert_allclose(diff[:,left],r[:,right],atol=1e-6,rtol=1e-6)
    # Negative control for aliasing: the degree n basis function vanishes at its n probes.
    aliased = np.cos(32*np.arccos(b.x))
    assert np.max(abs(aliased)) < 1e-12 and np.max(abs(np.cos(32*np.arccos(GRID)))) > .99
    print("Independent derivative, integral, polynomial and alias checks passed.")


if __name__ == "__main__":
    tests()
    search()
    memory()
