"""Separate changes of feature set, distance, training-only routing and feature cost."""
import time
import json
import numpy as np
import pandas as pd
from tasks import RES,save,digest
from scale_tasks import DIR,DEVELOPMENT,cached
from expand17 import restore,radial,take
from circuits import Kernel,mix,loo,rbf
from routing import screen_errors,route
from stats_mrs import interval,contrast
from select17 import remove_one


def transform(g,d,kind):
    if kind=='cosine':
        r=1/np.maximum(1.e-8,np.sqrt(np.maximum(0.,g.k.diagonal())))
        e=1/np.maximum(1.e-8,np.sqrt(np.maximum(0.,d)))
        return Kernel(g.k*r*r[:,None],g.l*r*e[:,None]).center()
    b=rbf(g,g.k.diagonal(),d,float(kind) if kind!='only' else 1.)
    return b if kind=='only' else mix([g,b])


def alignment(bank,y):
    t=y-y.mean(0)
    label=t@t.T
    a=np.array([np.sum(g.k*label)/max(1.e-9,np.linalg.norm(g.k)) for g in bank.values()])
    a=np.maximum(a,0.)
    return a/a.sum() if a.sum()>1.e-10 else np.ones(len(bank))/len(bank)


def one(d):
    h,D,y,t=restore(d)
    base,G,_,_=restore(d,'base')
    base['C']=h['C'];G['C']=D['C']
    rows=[]
    group=json.loads((DIR/'extended'/f'{d}.json').read_text())['meta']['group']
    for tag,bank,diag in [('wide',h,D),('base',base,G)]:
        def evaluate(name,z,weights=None):
            if weights is None:
                weights=route(screen_errors(z,y))
            W=dict(zip(z,weights))
            R=mix(list(z.values()),weights)
            u=R.predict(y)
            p=u.argmax(1)
            hits=int((p==t).sum())
            rows.append(dict(dataset=d,group=group,config=tag,variant=name,n=len(t),correct=hits,
                     acc=100*hits/len(t),hash=digest(p),**{'w_'+k:float(W.get(k,0)) for k in bank}))
            return weights
        rad=radial(bank,diag)
        linw=evaluate('linear',bank)
        radw=evaluate('joint',rad)
        evaluate('linear_noC',take(bank,'RHQX'))
        evaluate('joint_noC',take(rad,'RHQX'))
        evaluate('linear_RH',take(bank,'RH'))
        evaluate('joint_RH',take(rad,'RH'))
        evaluate('linear_C',take(bank,'C'))
        evaluate('joint_C',take(rad,'C'))
        evaluate('joint_keep_linear_weights',rad,linw)
        evaluate('linear_use_joint_weights',bank,radw)
        evaluate('equal',rad,np.ones(5)/5)
        evaluate('equal_linear',bank,np.ones(5)/5)
        evaluate('alignment',rad,alignment(rad,y))
        evaluate('alignment_linear',bank,alignment(bank,y))
        for k in bank:
            if k!='C':
                evaluate('joint_no'+k,{j:b for j,b in rad.items() if j!=k})
            evaluate('linear_add_'+k,{j:(rad if j==k else bank)[j] for j in bank})
            evaluate('joint_off_'+k,{j:(bank if j==k else rad)[j] for j in bank})
        for style in ['0.25','4','only','cosine']:
            evaluate('joint_'+style,{k:transform(a,diag[k],style) for k,a in bank.items()})
    return rows


def report(rows):
    z=save(rows,'17/mechanisms')
    mrh=pd.read_csv(RES/'17/mrh.csv').set_index('dataset')
    prior=pd.read_csv(RES/'17/scale.csv').set_index(['dataset','policy'])
    assert not z.duplicated(['dataset','config','variant']).any()
    mapping=dict(linear='wide_C',linear_noC='wide',joint='wide_radial_C',joint_noC='wide_radial')
    base_lookup={'linear_noC':'base'}
    for r in z.itertuples():
        key=(mapping if r.config=='wide' else base_lookup).get(r.variant)
        if key:
            assert prior.loc[(r.dataset,key),'hash']==r.hash,(r.dataset,key)
    out=[];influ=[];pairs=[]
    for cfg,part in z.groupby('config'):
        q=part.pivot(index=['dataset','group'],columns='variant',values='acc').reset_index()
        q=q.join(mrh[['acc']].rename(columns={'acc':'mrh'}),on='dataset')
        q['zero']=0.
        q['interaction']=q.joint-q.joint_noC-q.linear+q.linear_noC
        for key,g in q.groupby('group'):
            diff=g.joint.mean()-g.mrh.mean()
            influ.append(dict(group=key,config=cfg,compared_to_mrh=diff))
        for col in q.columns[2:]:
            if col not in ['zero','interaction']:
                out.append(dict(config=cfg,variant=col,sources=q.groupby('group')[col].mean().mean(),
                             tasks=q[col].mean()))
        for a,b in [('joint',k) for k in q.columns[2:] if k not in ['joint','zero','interaction']]+[
                    ('linear','linear_noC'),('joint_noC','linear_noC'),('interaction','zero'),
                    ('joint_keep_linear_weights','linear'),('linear_use_joint_weights','linear'),
                    ('linear','alignment_linear')]:
            pairs.append(dict(config=cfg,**contrast(q,a,b),**remove_one(q,a,b)))
    save(influ,'17/influence')
    u=save(out,'17/mechanism_means')
    v=save(pairs,'17/mechanism_contrasts')
    print(u.sort_values('sources',ascending=False).head(14).round(3).to_string(index=False))
    print(v[(v.config=='wide')&((v.right.isin(['zero','mrh','linear','joint_noC','linear_noC',
             'equal','alignment','joint_keep_linear_weights'])))][['left','right','group_mean','low','high',
             'min_loo','max_loo']].round(3).to_string(index=False))


if __name__=='__main__':
    rows=[]
    for i,d in enumerate(DEVELOPMENT):
        rows+=cached('mechanism',d,one)
        print(i+1,d,flush=True)
    report(rows)
