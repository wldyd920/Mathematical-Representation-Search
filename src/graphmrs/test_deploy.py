"""CPU integration and independent program interpreter checks. Uses only synthetic data."""
from shared import WORK,HERE,save,table,digest,np
import subprocess
import tempfile
import sys
import json
from pathlib import Path
from execute import Block,Candidate,view,assemble,TrialBank,warm,measure,fit_view
from programs import Program,MAPS,VIEWS,HEADS,panels,all_programs
from mrs25 import prepared,design,design_and_fit,infer_chunks
from threadpoolctl import threadpool_limits
import torch


def interpret(program,x,t):
    # Independent dispatch along the published instruction dependencies.
    buf=[]
    for op,inputs,key in program.instructions():
        if op=='x':
            buf.append((x,t))
        elif op in VIEWS:
            assert VIEWS[key]==op
            buf.append(tuple(view(v,key) for v in buf[inputs[0]]))
        elif op in MAPS:
            a,b=buf[inputs[0]]
            block=Block(key)
            buf.append((block.fit(a),block.apply(b)))
        elif op=='scale':  # Block.fit and apply include this step.
            buf.append(buf[inputs[0]])
        elif op=='product':
            a,b=[buf[i] for i in inputs]
            def prod(a,b):
                n=min(128,a.shape[1],b.shape[1])
                return a[:,np.linspace(0,a.shape[1]-1,n).astype(int)]*b[:,np.linspace(0,b.shape[1]-1,n).astype(int)]
            buf.append((prod(a[0],b[0]),prod(a[1],b[1])))
        elif op=='stack':
            buf.append(tuple([buf[i][k] for i in inputs] for k in (0,1)))
        elif op in HEADS:
            z=buf[inputs[0]][1]
            if isinstance(z,np.ndarray):
                z=[z]
            # All exercise inputs are small. Respect the compiled feature cap
            # before forming cross features using already selected coordinates.
            cap=(512,512,256,96)[key]
            selected=[w[:,np.linspace(0,w.shape[1]-1,min(w.shape[1],cap)).astype(int)]
                      for w in z[:len(program.paths)]]
            if program.join==2:
                selected.append(prod(*selected))
            if key<2:
                selected=[w/np.sqrt(w.shape[1]) for w in selected]
            return np.asarray(np.hstack(selected),dtype='f4')
        else:
            raise ValueError(op)


def check():
    warm()
    rng=np.random.default_rng(2525)
    x=rng.normal(size=(40,3,32)).astype('f4')
    y=np.arange(len(x))%3
    q=rng.normal(size=(9,3,32)).astype('f4')
    bank=TrialBank(x,y,q)
    tests=[]
    def add(name,val):
        assert val,(name,val)
        tests.append(dict(test=name,passed=True))
    for p in [Program(0,-1,0,3),Program(1,2,1,2),Program(3,12,2,0),
              Program(4,7,2,1),Program(8,11,2,3),Program(10,15,1,2)]:
        m=Candidate(p).fit(x,y)
        add('instructions '+p.code,np.allclose(interpret(p,x,q),m.transform(q),rtol=1.e-6))
        add('batch and cache '+p.code,np.array_equal(bank.fit_one(p)[0],infer_chunks(m,q,step=3)))
    x[0,0,2]=np.nan
    add('per-series imputation',np.isfinite(prepared(x)).all())
    for state in ['A','D']:
        report,model=design_and_fit(x,y,state)
        add(state+' unique pool',len(set(a['program'] for a in report['candidates']))==16)
        add(state+' not altered by test batch',infer_chunks(model,q[:1])[0]==infer_chunks(model,q)[0])
        unfit=design_and_fit(x,y,state,fit=False)[0]
        add(state+' deterministic selection',unfit=={k:v for k,v in report.items() if k!='fit_rows'})
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        p=Path(tmp)
        np.savez(p/'train.npz',X=x,y=y)
        np.save(p/'query.npy',q)
        subprocess.run([sys.executable,str(HERE/'mrs25.py'),str(p/'train.npz'),
              str(p/'run'),'--query',str(p/'query.npy')],check=True)
        exported=json.loads((p/'run/design.json').read_text(encoding='utf8'))
        add('standalone formula',exported['formula']==report['formula'])
        add('standalone labels',np.array_equal(np.load(p/'run/predictions.npy'),infer_chunks(model,q)))
    print(save("25/deployment_checks",tests).to_string(index=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        check()
