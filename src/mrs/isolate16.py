"""Hold the chosen loss program fixed while removing one term at a time."""
from converge16 import (data,DEVELOPMENT,SEEDS,CACHE,RES,np,pd,save,origin,json,contrast,
                        Basis,Rule,Loss,residual,targets,ALPHA,families,replace,optimize)

FOLDER=CACHE/'isolate16'
FOLDER.mkdir(exist_ok=True)


def analyze(d,s,old,control):
    path=FOLDER/f'{d}-{s}.json'
    if path.exists():
        return json.loads(path.read_text())
    Y,y,i,j,inner,outer,anchor=data(d,s)
    if len(j)==0:
        return []
    basis=Basis(outer['R'],Y)
    programs=families()
    loss=programs['joint'][int(old.loc['joint','index'])].loss
    other=programs['loss'][int(old.loc['loss','index'])].loss
    g=basis.mean-Y
    f=np.broadcast_to(basis.mean,g.shape)
    h,_=residual(f,targets(Y,loss),loss)
    a=float((h*g).sum()/np.sum(g*g))
    assert a>0
    records=[]
    def add(name,p,ok=1,norm=None):
        hit=int((p.argmax(1)==y).sum())
        records.append(dict(dataset=d,group=origin(d),seed=s,policy=name,n=len(y),
                    correct=hit,acc=100*hit/len(y),initial=a,success=ok,gradient=norm))
        return hit
    choices={'chosen':loss,'independent_loss':other,'no_class':replace(loss,balance=0.),
             'no_smooth':replace(loss,smooth=0.),'no_margin':replace(loss,margin=0.),
             'no_class_or_smooth':replace(loss,smooth=0.,balance=0.),
             'square_matched':Loss(balance=loss.balance,smooth=loss.smooth)}
    for k,l in choices.items():
        p,_,norm,_,ok=optimize(basis,l)
        n=add(k,p,ok,norm)
        if k=='chosen':
            assert n==control
    add('square_scale',outer['R'].predict(Y,ALPHA/a))
    add('base',outer['R'].predict(Y))
    alpha=programs['ridge'][int(old.loc['ridge','index'])].alpha
    assert add('tuned',outer['R'].predict(Y,alpha))==old.loc['ridge','correct']
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(records,allow_nan=False))
    tmp.replace(path)
    return records


def main():
    z=pd.read_csv(RES/'16/metrics.csv')
    q=z[z['shape']=='R'].set_index(['dataset','seed','method']).sort_index()
    c=pd.read_csv(RES/'16/long.csv').query("method=='learned_lbfgs'").set_index(['dataset','seed']).correct
    r=[]
    for k,d in enumerate(DEVELOPMENT):
        for s in SEEDS:
            r+=analyze(d,s,q.loc[(d,s)],c.get((d,s),-1))
        if (k+1)%25==0:
            print('isolated',k+1,flush=True)
    a=save(r,'16/isolate')
    assert len(a)==2940
    w=a.pivot_table(index=['dataset','group'],columns='policy',values='acc').reset_index()
    means=w.groupby('group').mean(numeric_only=True).mean()
    cs=[dict(**contrast(w,'chosen',u),score=means[u]) for u in w.columns[2:] if u!='chosen']
    print(save(cs,'16/isolate_contrasts')[['right','score','group_mean','low','high']].round(4).to_string(index=False))
    print('convergence',a.success.value_counts().to_dict(),'worst gradient',a.gradient.max())


if __name__=='__main__':
    main()
