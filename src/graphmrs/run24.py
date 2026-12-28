"""Prospective feedback on 18 sources. Save all choices before transfer scoring."""
import json
import sys
import time
from shared import WORK,OUT,np,pd,seedof,save,table,digest,shafile
from data22 import reps,stage_split,describe
from programs import Program
from predictor import material,predict,torch
from policy import start_state,UNIVERSE,CODES,INDEX,KNOWN
from feedback import (ARMS,MARKS,SEEDS,Updater,checkpoint,restore,state_digest,rank_offer)
from execute import TrialBank,warm
from threadpoolctl import threadpool_limits

D=WORK/'runs24-v2'
D.mkdir(exist_ok=True)
DEPLOY_SEED=SEEDS[0]


def snapshot(worker,seed,step,public,tasks,prior):
    arm=worker.arm
    state=D/f'{arm}_{seed}_{step}.npz'
    checkpoint(worker,state)
    pred,gen=restore(state)
    assert state_digest(pred)==state_digest(worker.pred)
    assert state_digest(gen)==state_digest(worker.gen)
    x,y,ps=prior
    with torch.no_grad():
        info=predict(pred,x,ps[:96])
        err=float(abs(info[:,:,0]-y[:,:96,0].numpy()).mean())
        pick=np.argmax(info[:,:,1],axis=1)
        acc=float(y.numpy()[np.arange(len(y)),pick,0].mean())
    public['state'].append(dict(seed=seed,arm=arm,experience=step,
        predictor=state_digest(pred),generator=state_digest(gen),initial_mae=err,
        initial_selected=acc,archive=shafile(state)))
    for d,z in tasks.items():
        offer,order,out,p=rank_offer(pred,gen,z,seedof(('transfer',seed,d)))
        w=int(order[0])
        first=int(offer[w])
        public['choices'].append(dict(seed=seed,arm=arm,experience=step,dataset=d,
             program=CODES[first],index=first,novel=int(first not in KNOWN),
             probability=p[first],entropy=float(-(p*np.log(np.maximum(1.e-12,p))).sum()),
             rank_score=out[w,1],estimated=out[w,0],seconds=np.exp(out[w,2]),
             feature_bytes=np.exp(out[w,3]),winner_slot=w,
             proposal_ids='-'.join(map(str,offer)),
             forecast_hash=digest(out.astype('<f4').tobytes())))


def generate():
    warm()
    prior=material()
    fit0,gen0,anchor=start_state(np.arange(50))
    print('prior',CODES[anchor],state_digest(fit0)[:10],state_digest(gen0)[:10],flush=True)
    # Transfer outcomes are discarded by the context builder and never returned here.
    def context(d):
        x,y,*_=stage_split(d)
        return describe(x,y)
    tasks={d:context(d) for d in reps('transfer')}
    feedback=reps('feedback')
    assert len(tasks)==20 and len(feedback)==18 and set(feedback).isdisjoint(tasks)
    # With these TRAIN-only descriptors, feedback can be replayed without any raw panels.
    z={**tasks,**{d:context(d) for d in feedback}}
    save('24/context',[dict(dataset=d,**{'z'+str(i):v for i,v in enumerate(z[d])})
                       for d in sorted(z)])
    for seed in SEEDS:
        public={s:[] for s in ('state','updates','feedback','choices','episodes')}
        workers={k:Updater(k,fit0,gen0,prior,anchor) for k in ARMS}
        for w in workers.values():
            snapshot(w,seed,0,public,tasks,prior)
        sequence=np.random.default_rng(seed).permutation(feedback)
        for step,d in enumerate(sequence,1):
            d=str(d)
            start=time.perf_counter()
            x,y,q,t,split=stage_split(d)
            idx=describe(x,y)
            bank=TrialBank(x,y,q)
            trial={}
            order=np.random.default_rng(seedof((seed,step,"order"))).permutation(list(ARMS))
            # Proposals are decided before fitting any of the five programs for the task.
            plan={a:workers[a].submit(idx,(seed,d)) for a in order}
            for a in order:
                w=workers[a]
                ids,forecast,logprobs,offer=plan[a]
                observed=[]
                for pos,item in enumerate(ids):
                    reuse=item in trial
                    if not reuse:
                        labels,times=bank.fit_one(UNIVERSE[item])
                        trial[item]=dict(**times,hits=int((labels==t).sum()),n=len(t),
                                        pred_hash=digest(labels.astype('<i8').tobytes()))
                    record=trial[item]
                    acc=record['hits']/record['n']
                    observed.append([acc,np.log(max(record['fit'],1.e-6)),np.log(record['feature_bytes'])])
                    public['feedback'].append(dict(seed=seed,step=step,dataset=d,arm=a,slot=pos,
                        program=CODES[item],role=('anchor' if pos==0 else 'recommended' if pos==1 else 'sample'),
                        logp='' if pos<2 else float(logprobs[pos-2]),estimated=forecast[pos,0],
                        rank_score=forecast[pos,1],reused=int(reuse),**record))
                stats=w.refresh(idx,ids,observed,(seed,d))
                public['updates'].append(dict(seed=seed,step=step,dataset=d,arm=a,
                                    proposal_ids='-'.join(map(str,offer)),**stats))
            elapsed=time.perf_counter()-start
            public['episodes'].append(dict(seed_order=seed,step=step,wall=elapsed,
                                           executions=len(trial),**split))
            if step in MARKS:
                for w in workers.values():
                    snapshot(w,seed,step,public,tasks,prior)
            print(seed,step,d,len(trial),round(elapsed,2),flush=True)
        for key,rows in public.items():
            pd.DataFrame(rows).to_csv(D/f'{key}_{seed}.csv',float_format='%.12g',index=False)
    for key in public:
        frame=pd.concat([pd.read_csv(D/f'{key}_{s}.csv',keep_default_na=False) for s in SEEDS])
        save('24/'+key,frame)
    audit()


def audit():
    events=table('24/feedback')
    steps=table('24/updates')
    states=table('24/state')
    picks=table('24/choices')
    assert len(events)==18*3*8*5 and len(picks)==20*3*8*4
    assert set(picks.dataset).isdisjoint(events.dataset)
    assert events.groupby(['seed','step','arm']).program.nunique().eq(5).all()
    assert events.groupby(['seed','step','program']).pred_hash.nunique().max()==1
    for arm in ARMS:
        s=steps.loc[steps.arm==arm]
        assert ((s.delta_pred>0)==(arm in 'BDEFGH')).all()
        assert ((s.delta_gen>0)==(arm in 'CDEFGH')).all()
        assert (s.outcome_order.eq('0-1-2-3-4')==(arm!='F')).all()
    for seed,g in states.groupby('seed'):
        assert g[g.experience==0].predictor.nunique()==g[g.experience==0].generator.nunique()==1
        assert g[g.arm.isin(['A','B'])].generator.nunique()==1
        assert g[g.arm.isin(['A','C'])].predictor.nunique()==1
    assert picks[picks.experience==0].groupby(['dataset','seed']).program.nunique().max()==1
    assert picks[picks.arm=='A'].groupby(['dataset','seed']).program.nunique().max()==1
    for r in picks.itertuples():
        ids=r.proposal_ids.split('-')
        assert len(set(ids))==16 and CODES[int(ids[r.winner_slot])]==r.program
    print("verified",len(events),"charged fits",len(picks),"out-of-source choices",
          int((events.reused==0).sum()),"fresh executions",flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        {'generate':generate,'audit':audit}[sys.argv[1]]()
