"""Replay 432 updates from the published CPU observations with no classifiers refit."""
from shared import HERE,WORK,table,save,seedof,shafile,np
import torch
from feedback import Updater,restore,state_digest,rank_offer,checkpoint,MARKS
from policy import INDEX,UNIVERSE,CODES,best_fixed
from predictor import material
from data22 import describe,stage_split
from threadpoolctl import threadpool_limits
from pathlib import Path


def replay():
    states=table('24/state')
    events=table('24/feedback')
    given=table('24/choices')
    priors=material()
    base,gen=restore(HERE/'A.npz')
    anchor=best_fixed(np.arange(50))
    x=table('24/context').set_index('dataset')
    assert x.shape==(38,47) and set(x.index)==set(events.dataset)|set(given.dataset)
    z={d:row.to_numpy(dtype='f4') for d,row in x.iterrows()}
    out=[]
    home=WORK/'replay24-v2'
    home.mkdir(exist_ok=True)
    for (seed,arm),ev in events.groupby(['seed','arm']):
        w=Updater(arm,base,gen,priors,anchor)
        def verify(step):
            truth=states[(states.seed==seed)&(states.arm==arm)&(states.experience==step)].iloc[0]
            file=home/f'{arm}_{seed}_{step}.npz'
            checkpoint(w,file)
            subset=given[(given.seed==seed)&(given.arm==arm)&(given.experience==step)]
            correct=0
            for row in subset.itertuples():
                offer,order,scores,prob=rank_offer(w.pred,w.gen,z[row.dataset],
                                    seedof(('transfer',seed,row.dataset)))
                correct+=int(CODES[offer[order[0]]]==row.program)
            out.append(dict(seed=seed,arm=arm,experience=step,n=len(subset),matched=correct,
                    generator_hash=int(state_digest(w.gen)==truth.generator),
                    predictor_hash=int(state_digest(w.pred)==truth.predictor),
                    archive_hash=int(shafile(file)==truth.archive)))
        verify(0)
        for step,e in ev.groupby('step'):
            e=e.sort_values('slot')
            d=e.dataset.iloc[0]
            ix=[CODES.index(s) for s in e.program]
            obs=np.stack([e.hits/e.n,np.log(e.fit.clip(lower=1.e-6)),np.log(e.feature_bytes)],axis=-1)
            w.refresh(z[d],ix,obs,(seed,d))
            if step in MARKS:
                verify(step)
        print('replayed',seed,arm,sum(x['matched'] for x in out[-4:]),flush=True)
    result=save('24/replay',out)
    print(result[['matched','n','generator_hash','predictor_hash','archive_hash']].sum())
    assert result.n.sum()==1920 and (result.n==result.matched).all()
    assert result[['generator_hash','predictor_hash','archive_hash']].eq(1).all().all()


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        replay()
