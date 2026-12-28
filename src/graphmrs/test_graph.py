"""Diagnostics independent of the performance table."""
import itertools
import torch
import numpy as np
from graph import Graph, pack, CellPredictor, Encoder, distances, cell_graph
from cells20 import parse,cell,path_key,OPS,PATHS,EDGES
from shared import save


def check():
    torch.manual_seed(2100)
    torch.set_num_threads(1)
    rows=[]
    def record(name,error,tol=1.e-5):
        assert np.isfinite(error) and error<=tol,(name,error,tol)
        rows.append(dict(test=name,error=error,tolerance=tol))
    def close(name,a,b):
        record(name,(a-b).abs().max().item())
    for c in itertools.product(OPS.values(),repeat=6):
        code=''.join(c)
        assert parse(cell(code))==code
        words=[['x']]
        for dest in (1,2,3):
            words.append([u+(op if op!='s' else '') for (i,j),op in zip(EDGES,code)
                          if j==dest and op!='z' for u in words[i]])
        assert ('|'.join(sorted(words[3])) or 'dead')==path_key(code)
    record("15625 cells: independent path expansion and serialization",0,0)
    gs=[cell_graph('sazabp'),cell_graph('pazabs')]
    x=pack(gs)
    perm=torch.randperm(x[0].shape[1])
    y=(x[0][:,perm],x[1][:,perm],x[2][:,perm][:,:,perm])
    enc=Encoder()
    close('reindexing',enc(*x),enc(*y))
    short=Graph()
    a=short.add("x")
    b=short.add("diff",[a])
    short.add("sub",[a,b],ordered=True)
    t=pack([short])
    close("padding",enc(*t),enc(*pack([short,gs[0]]))[:1])
    short.parents[2]=[b,a]
    record("ordered argument swap detected",int(torch.allclose(enc(*t),enc(*pack([short])))),0)
    short.ordered[2]=False
    m=enc(*pack([short]))
    short.parents[2]=[a,b]
    close("commutative input swap",m,enc(*pack([short])))
    shared=Graph()
    shared.add('x');shared.add('diff',[0]);shared.add('add',[1,1])
    copied=Graph()
    copied.add('x');copied.add('diff',[0]);copied.add('diff',[0]);copied.add('add',[1,2])
    record("cached and recomputed subexpression have distinct graphs",
           int(torch.allclose(enc(*pack([shared])),enc(*pack([copied])))),0)
    rev=(t[0],t[1],t[2].transpose(1,2))
    record("edge reversal detected",int(torch.allclose(enc(*t),enc(*rev))),0)
    a,b=enc(*x)
    record("identical counts different connections",int(torch.allclose(a,b)),0)
    a,b=Encoder('set')(*x)
    close("bag control",a,b)
    for geom in ('euclid','product','poincare'):
        u=torch.randn(12,16)*.25
        d=distances(u,u,geom)
        close(geom+" symmetry",d,d.T)
        record(geom+" self distance with epsilon",float(torch.abs(d.diag()-1.e-4).max()))
        m=CellPredictor('dag',geom)
        loss=m(*x).square().mean()
        loss.backward()
        record(geom+" finite gradients",int(not all(p.grad is not None and
                        torch.isfinite(p.grad).all() for p in m.parameters())),0)
    r=torch.tensor([[1.0]+[0.0]*15])
    close("hyperbolic radial distance",distances(0*r,r,'poincare'),torch.ones(1,1))
    print(save('21/tests',rows).to_string(index=False))


if __name__=='__main__':
    check()
