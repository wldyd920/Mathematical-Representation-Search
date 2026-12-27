"""Long-run and objective-matched controls on the prespecified stage 16 R design."""
from learn16 import data,DEVELOPMENT,SEEDS,CACHE,RES,np,pd,save,origin,json,contrast
from rules16 import Basis,Rule,Update,Loss,residual,targets,criterion,EXACT,CE,ALPHA,families
from scipy.optimize import minimize
from dataclasses import replace

FOLDER=CACHE/'converged16'
FOLDER.mkdir(exist_ok=True)


def optimize(b,l):
    target=targets(b.Y,l)
    def value(w):
        W=w.reshape(b.Y.shape)
        r,q=residual(b.Z@W+b.mean,target,l,True)
        return float(q+.5*ALPHA*np.sum(W*W)),(b.Z.T@r+ALPHA*W).ravel()
    opt=minimize(value,np.zeros(b.Y.size),jac=True,method='L-BFGS-B',
                 options={'ftol':1.e-13,'gtol':1.e-9,'maxiter':600,'maxls':40})
    estimate=b.Zv@opt.x.reshape(b.Y.shape)+b.mean
    return estimate,opt.fun/len(b.Y),float(np.linalg.norm(opt.jac)),int(opt.nit),int(opt.success)


def do_one(d,s,seen):
    tmp=FOLDER/f'{d}-{s}.json'
    if tmp.exists():
        return json.loads(tmp.read_text())
    Y,t,i,j,inner,outer,anchors=data(d,s)
    if not len(j):
        return []
    train=Basis(inner['R'],Y[i])
    refit=Basis(outer['R'],Y)
    rs=families()
    joint=rs['joint'][int(seen.loc['joint','index'])]
    results=[]
    baselines={}
    def store(name,p,loss,objective,g,steps,success=1,k=-1):
        n=int((p.argmax(1)==t).sum())
        if name in ['joint16','adam16','base']:
            assert n==seen.loc[name.replace('16',''),'correct']
        results.append(dict(dataset=d,group=origin(d),seed=s,method=name,loss=loss,
                   n=len(t),correct=n,acc=100*n/len(t),objective=float(objective),grad_norm=float(g),
                   steps=steps,ok=success,index=k))
    for key,l in [('ce',CE),('learned',joint.loss)]:
        p,f,g,it,ok=optimize(refit,l)
        store(key+'_lbfgs',p,key,f,g,it,ok)
        baselines[key]=f
    def eval_rule(name,r,l,steps=16,k=-1):
        p,w,f,g=refit.run(r,steps=steps,return_loss=True)
        store(name,p,l,f,g,steps,k=k)
        if name=='base':
            baselines['square']=f
    eval_rule('base',EXACT,'square',0)
    for step in [16,128]:
        eval_rule('joint'+str(step),joint,'learned',step)
        for key,loss,kind in [('adam',CE,'ce'),('adam_square',Loss(),'square')]:
            candidates=[replace(a,loss=loss) for a in rs['adam']]
            k=int(np.argmin([criterion(train.run(a,steps=step),Y[j]) for a in candidates]))
            if key=='adam' and step==16:
                assert k==seen.loc['adam','index']
            eval_rule(key+str(step),candidates[k],kind,step,k)
    eval_rule('same_loss',Rule(joint.loss,Update()),'learned')
    eval_rule('same_update',Rule(Loss(),joint.update),'square')
    for r in results:
        gap=r['objective']-baselines[r['loss']]
        assert gap>=-1.e-6
        r['objective_gap']=gap
    dest=tmp.with_suffix('.part')
    dest.write_text(json.dumps(results,allow_nan=False))
    dest.replace(tmp)
    return results


def main():
    z=pd.read_csv(RES/'16/metrics.csv')
    q=z[z['shape']=='R'].set_index(['dataset','seed','method']).sort_index()
    results=[]
    for j,d in enumerate(DEVELOPMENT):
        for s in SEEDS:
            results+=do_one(d,s,q.loc[(d,s)])
        if (j+1)%10==0:
            print('reoptimized',j+1,flush=True)
    a=save(results,'16/long')
    assert len(a)==294*11
    w=a.pivot_table(index=['dataset','group'],columns='method',values='acc').reset_index()
    g=w.groupby('group').mean(numeric_only=True).mean()
    rows=[]
    for k,h in a.groupby('method'):
        rows.append(dict(method=k,mean=g[k],median_gap=h.objective_gap.median(),grad_norm=h.grad_norm.median(),
                     max_grad=h.grad_norm.max(),steps=h.steps.median(),fail=int((h.ok!=1).sum())))
    print(save(rows,'16/long_summary').round(6).to_string(index=False))
    cs=[contrast(w,k,h) for k,h in [('joint16','adam16'),('joint16','adam128'),('joint16','ce_lbfgs'),
        ('joint16','joint128'),('joint16','learned_lbfgs'),('joint16','same_loss'),('joint16','same_update'),
        ('adam128','adam16'),('adam_square128','adam_square16'),('ce_lbfgs','adam128'),
        ('base','ce_lbfgs'),('base','learned_lbfgs'),('base','adam_square128')]]
    print(save(cs,'16/long_contrasts')[['left','right','group_mean','low','high']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
