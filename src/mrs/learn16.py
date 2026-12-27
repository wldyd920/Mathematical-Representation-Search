"""Paired search for objectives and state updates on the frozen stage 15 design."""
from design15 import (CACHE,FAMILIES,filepath,DEVELOPMENT,SEEDS,RES,np,pd,digest,
                       save,origin,decode,evaluate,BASE,contrast,json,time,holm)
from rules16 import Basis,STEPS,EXACT,families,asdict,criterion
from check_rules import validate
from circuits import Kernel

DIR=CACHE/'programs-16-v1'
DIR.mkdir(exist_ok=True)
ARMS=families()
MODELS=[*ARMS,'base','first']
SHAPES=['R','fixed']


def get_kernel(grams,shape):
    return grams['R'] if shape=='R' else evaluate(BASE,grams)


def train(rule,basis,block,Y):
    if rule.update.kind=='closed':
        return block.predict(Y,rule.alpha)
    return basis.run(rule)


def search(basis,block,Y,T):
    records=[]; decision={}
    # Each method builds its own curvature operators. All share the eigenspace.
    for name,rules in ARMS.items():
        basis.precision.clear()
        scores=[]
        for k,r in enumerate(rules):
            t0=time.perf_counter()
            ok=1
            try:
                p=train(r,basis,block,Y)
                value=criterion(p,T)
                hit=int((p.argmax(1)==T.argmax(1)).sum())
                assert np.isfinite(value)
            except ArithmeticError:
                value=1.e8
                hit=0
                ok=0
            dt=time.perf_counter()-t0
            records.append(dict(method=name,index=k,n=len(T),correct=hit,criterion=value,
                                seconds=dt,ok=ok,gradients=STEPS if name!='ridge' else 0))
            scores.append(value)
        i=int(np.argmin(scores))
        assert scores[i]<1.e8
        decision[name]=(i,rules[i])
    return records,decision


def data(d,s):
    with np.load(filepath(d,s),allow_pickle=False) as z:
        Y,t=z['Y'],z['truth']
        i,j=z['i'],z['j']
        inner=decode(z,'in_') if len(j) else None
        outer=decode(z,'out_')
        anchors={k:z['pred_'+k] for k in SHAPES}
    return Y,t,i,j,inner,outer,anchors


def prepare(block,Y):
    start=time.perf_counter()
    a=Basis(block,Y)
    return a,time.perf_counter()-start


def run_one(d,s,shape):
    dest=DIR/f'{d}-{s}-{shape}.json'
    if dest.exists():
        return json.loads(dest.read_text())
    Y,t,i,j,inner,outer,anchors=data(d,s)
    meta=dict(dataset=d,group=origin(d),seed=s,shape=shape,fit=len(Y),classes=Y.shape[1])
    if len(j):
        b=get_kernel(inner,shape)
        basis,prep=prepare(b,Y[i])
        records,decision=search(basis,b,Y[i],Y[j])
    else:
        records=[]
        prep=0.
        decision={k:(-1,EXACT) for k in ARMS}
    decision['base']=(-1,EXACT)
    decision['first']=(0,ARMS['joint'][0]) if len(j) else (-1,EXACT)
    K=get_kernel(outer,shape)
    basis,final_prep=prepare(K,Y)
    rows=[]
    for name,(index,r) in decision.items():
        basis.precision.clear()
        tic=time.perf_counter()
        pred=train(r,basis,K,Y)
        elapsed=time.perf_counter()-tic
        out=pred.argmax(1).astype(np.int16)
        assert np.isfinite(pred).all()
        if name=='base':
            assert np.array_equal(out,anchors[shape])
        hit=int((out==t).sum())
        timing=sum(p['seconds'] for p in records if p['method']==name)
        init=(prep if name in ARMS and name!='ridge' else 0.)+(final_prep if r.update.kind!='closed' else 0.)
        rows.append(dict(**meta,method=name,index=index,n=len(t),correct=hit,acc=100*hit/len(t),
               program='base' if index==-1 else ('joint' if name=='first' else name)+str(index),
               prep_s=init,search_s=timing,final_s=elapsed,total_s=init+timing+elapsed,
               gradients=(STEPS if r.update.kind!='closed' else 0)+sum(p['gradients'] for p in records if p['method']==name),
               hash=digest(out)))
    tmp=dest.with_suffix('.part')
    raw=rows,[dict(**meta,**r) for r in records]
    tmp.write_text(json.dumps(raw,allow_nan=False))
    tmp.replace(dest)
    return raw


def save_programs():
    def recipe(k,rule):
        return dict(id=k,**asdict(rule.loss),**asdict(rule.update),alpha=rule.alpha,
                    definition=json.dumps(asdict(rule),separators=(',',':')))
    save([recipe('base',EXACT)]+[recipe(k+str(i),r) for k,v in ARMS.items() for i,r in enumerate(v)],
         '16/programs')


def main():
    save([validate()],'16/numerics',precision='%.17g')
    save_programs()
    rows=[]; records=[]
    for n,d in enumerate(DEVELOPMENT):
        for s in SEEDS:
            for shape in SHAPES:
                r,t=run_one(d,s,shape)
                rows+=r; records+=t
        if (n+1)%10==0:
            print('programs checked',n+1,flush=True)
    x=save(rows,'16/metrics')
    y=save(records,'16/selection',precision='%.17g')
    assert len(x)==150*2*2*len(MODELS) and len(y)==294*2*7*8
    np.testing.assert_allclose(x.acc,100*x.correct/x.n)
    print('tested',len(y),'nonfinite',(y.ok==0).sum())
    summary=[]; tests=[]
    for shape in SHAPES:
        a=x[x['shape']==shape]
        w=a.pivot_table(index=['dataset','group'],columns='method',values='acc').reset_index()
        for key in MODELS:
            z=a[a.method==key]
            summary.append(dict(shape=shape,method=key,mean=z.groupby('group').acc.mean().mean(),
                task_mean=z.acc.mean(),search=z.search_s.median(),prep=z.prep_s.median(),
                final=z.final_s.median(),total=z.total_s.median(),gradients=z.gradients.median()))
        contrasts=[]
        for k in ['ridge','adam','loss','update','gradient','base','first','shifted']:
            contrasts.append(dict(shape=shape,**contrast(w,'joint',k)))
        for l,r in [('ridge','base'),('loss','base'),('update','base'),('adam','base'),('loss','ridge')]:
            contrasts.append(dict(shape=shape,**contrast(w,l,r)))
        for r,p in zip(contrasts[:4],holm([r['sign_p'] for r in contrasts[:4]])):
            r['adjusted']=p
            r['passed']=bool(r['group_mean']>=.5 and r['low']>0 and p<.05)
        tests+=contrasts
    print(save(summary,'16/summary')[['shape','method','mean','total','gradients']].round(5).to_string(index=False))
    print(save(tests,'16/contrasts')[['shape','left','right','group_mean','low','high']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
