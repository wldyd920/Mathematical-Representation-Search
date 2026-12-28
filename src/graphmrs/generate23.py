"""Freeze source-held-out proposals before joining any selected architecture to scores."""
import time
from shared import table,save,WORK,np,pd,seedof,digest
from data22 import order22,fold22,stage_split,describe
from policy import UNIVERSE,KNOWN,CODES,INDEX,REPEATS,proposals,train_generator,best_fixed
from predictor import material,initialize,predict,torch
from execute import TrialBank,warm
from programs import Program
from inference import contrast
from threadpoolctl import threadpool_limits
import sys


def propose():
    x,_,_=material()
    picks,examples=[],[]
    o=order22()
    for k in range(5):
        tr=[i for i,d in enumerate(o) if fold22(d)!=k]
        te=[i for i,d in enumerate(o) if fold22(d)==k]
        model=initialize(tr)
        policy=train_generator(tr)
        blind=train_generator(tr,True)
        prob={'conditional':policy.probabilities(x[te]),'blind':blind.probabilities(x[te]),
              'uniform':np.ones((len(te),len(UNIVERSE)))/len(UNIVERSE)}
        fixed=best_fixed(tr)
        for j,i in enumerate(te):
            d=o[i]
            for r in REPEATS:
                def choose(label,idx):
                    picks.append(dict(dataset=d,fold=k,repeat=r,method=label,
                                      program=CODES[idx],outside96=int(idx not in KNOWN)))
                choose('fixed',fixed)
                for name,q in prob.items():
                    ids=proposals(q[j],seedof((r,d,'offer')))
                    assert len(set(ids))==16
                    estimates=predict(model,x[i],[UNIVERSE[a] for a in ids])[0]
                    winner=int(np.argmax(estimates[:,1]))
                    choose(name,ids[winner])
                    choose(name+'_first',ids[0])
                    for j0,idx in enumerate(ids):
                        examples.append(dict(dataset=d,repeat=r,policy=name,order=j0,
                               program=CODES[idx],pi=q[j,idx],score=estimates[j0,1],
                               estimated=estimates[j0,0],selected=int(j0==winner),
                               outside96=int(idx not in KNOWN)))
        print("proposed",k,flush=True)
    save('23/choices',picks)
    save('23/proposals',examples)


def evaluate():
    warm()
    d=table('23/choices')
    data=table('22/measurements').set_index(['dataset','program'])
    results=[]
    for ds,grp in d.groupby("dataset"):
        x,y,q,t,_=stage_split(ds)
        bank=TrialBank(x,y,q)
        for program in grp.program.unique():
            if (ds,program) in data.index:
                s=data.loc[(ds,program)]
                log=dict(fit=s.fit,elapsed=s.elapsed,feature_bytes=s.feature_bytes)
                hits,n,sha,reused=s.hits,s.n,s.pred_hash,1
            else:
                yhat,log=bank.fit_one(Program.read(program))
                hits,n,sha,reused=(yhat==t).sum(),len(t),digest(yhat.astype('<i8').tobytes()),0
            results.append(dict(dataset=ds,program=program,hits=hits,n=n,pred_hash=sha,
                                reused22=reused,**log))
        print('fitted',ds,len(results),flush=True)
    scores=save("23/fits",results)
    z=d.merge(scores,on=['dataset','program'],validate='many_to_one')
    assert len(z)==len(d)
    z['accuracy']=100*z.hits/z.n
    av=z.groupby(['dataset','method'])[['accuracy','outside96','fit']].mean().reset_index()
    save("23/by_task",av)
    print(save('23/summary',av.groupby('method').agg(
        accuracy=('accuracy','mean'),outside96=('outside96','mean'),fit=('fit','median')).reset_index()))
    m=av.pivot(index="dataset",columns="method",values="accuracy")
    print(save("23/contrasts",[dict(left='conditional',right=method,**contrast(m.conditional,m[method]))
                             for method in m.columns if method!='conditional']).round(4).to_string(index=False))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        {'propose':propose,'evaluate':evaluate}[sys.argv[1]]()
