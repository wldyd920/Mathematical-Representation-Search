"""Training-only repeated recommendations, never reads any query, score or test label."""
import sys
from itertools import combinations
from scipy.stats import kendalltau
from threadpoolctl import threadpool_limits
from shared import WORK,OUT,HERE,table,save,np,pd,seedof,shafile
from panel25 import PANEL,DATASET_SEED,train
from data22 import describe
from feedback import restore
from policy import UNIVERSE,CODES,proposals
from predictor import predict
from mrs25 import WEIGHTS
from cross24 import choose
import torch


def run(names):
    g=np.random.default_rng(250177).gumbel(size=(512,len(UNIVERSE)))
    assert len(UNIVERSE)==1024
    observed={}
    models={}
    for key in ('A','D'):
        f=HERE/(key+'.npz')
        assert shafile(f)==WEIGHTS[key]
        models[key]=restore(f)
    frequencies,raw,stability,pairs=[],[],[],[]
    for d in names:
        x,y,_,_=train(d)
        z=describe(x,y)
        first=table('25/'+d+'/selection').set_index('method').program.to_dict()
        for label in ('A','D','uniform'):
            pred,gen=models['A' if label=='A' else 'D']
            probs=gen.probabilities(z)[0] if label!='uniform' else np.ones(len(UNIVERSE))/len(UNIVERSE)
            scores=predict(pred,z,UNIVERSE)[0][:,1]
            assert np.isfinite(scores).all()
            pool=choose(g,probs)
            best=pool[np.arange(len(pool)),scores[pool].argmax(1)]
            locked=proposals(probs,DATASET_SEED)
            assert CODES[locked[scores[locked].argmax()]]==first[label]
            count=np.bincount(best,minlength=len(CODES))
            assert count.sum()==len(pool)
            for j in range(len(count)):
                frequencies.append(dict(dataset=d,arm=label,program=CODES[j],probability=probs[j],
                          ranking_score=scores[j],selected=int(count[j])))
            observed[d,label]=probs,scores,best
            raw.append(dict(dataset=d,arm=label,frozen=first[label],
                frozen_repeat=float(count[CODES.index(first[label])]/len(pool)),
                full_pool=CODES[scores.argmax()],modal=CODES[count.argmax()],
                modal_rate=float(count.max()/len(pool)),unique=(count>0).sum(),
                effective=1/np.sum((count/len(pool))**2)))
            if label=='uniform':
                for arm in ('A','uniform'):
                    p,s,j=observed[d,arm]
                    v,t,k=observed[d,'D']
                    stability.append(dict(dataset=d,arm=arm,ref='D',same=(j==k).mean(),
                            tau=kendalltau(s,t).statistic,policy_tv=.5*abs(p-v).sum()))
    for a,b in combinations(names,2):
        for arm in ('A','D','uniform'):
            p,s,j=observed[a,arm]
            v,t,k=observed[b,arm]
            pairs.append(dict(first=a,second=b,arm=arm,auxiliary=int(PANEL[-1] in (a,b)),
                              same=(j==k).mean(),tau=kendalltau(s,t).statistic,
                              policy_tv=.5*abs(p-v).sum()))
    if list(names)==PANEL:
        save('25/stability',stability)
        save('25/stability_pairs',pairs)
        save('25/stability_tasks',raw)
        save('25/stability_outputs',frequencies)
    print(pd.DataFrame(raw).query("arm=='D'").round(4).to_string(index=False))
    base=pd.DataFrame(stability)
    print(base.loc[base.dataset!=PANEL[-1]].groupby('arm').mean(numeric_only=True))
    print(pd.DataFrame(pairs).query('auxiliary==0').groupby('arm').mean(numeric_only=True))


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(sys.argv[1:] or PANEL)
