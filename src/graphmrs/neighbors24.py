"""Evaluate frozen representations against a single, fixed bank of initial observations."""
from shared import np,pd,WORK,OUT,HERE,save,table,seedof
from policy import UNIVERSE,KNOWN
from feedback import restore,SEEDS
from predictor import Forecast,material,torch,INIT,pack
from data22 import reps
from cross24 import choose
from inference import contrast
from scipy.stats import kendalltau
from space21 import neighbors
from threadpoolctl import threadpool_limits


def representations(model,x,graphs):
    hidden=[]
    def before(layer,inputs):
        hidden.append(inputs[0].detach().cpu().numpy().astype(float))
    handle=model.head[-1].register_forward_pre_hook(before)
    try:
        with torch.no_grad():
            values=model(x,graphs).numpy()
            graph=model.enc(*graphs).numpy().astype(float)
    finally:
        handle.remove()
    assert len(hidden)==1 and hidden[0].shape==(*values.shape[:2],32)
    return hidden[0],graph,values


def query(y,train,test):
    tr=np.arange(len(train))
    te=np.arange(len(train),len(train)+len(test))
    return neighbors(np.vstack([train,test]),y[:,None],tr,te).ravel()


def bank(model,x,ys,u,graphs):
    # Construct once across all programs, then take only the 96 known per source for memory.
    h,g,values=representations(model,torch.cat([x,u]),graphs)
    target=ys[:,:96,0].numpy().ravel().astype(float)*100
    assert len(target)==4800
    ref=h[:50,KNOWN,:].reshape(4800,32)
    lookup=np.stack([query(target,ref,test) for test in h[50:]])
    raw=np.tile(g[KNOWN],(50,1))
    structure=query(target,raw,g)
    return dict(joint=lookup,graph=np.tile(structure,(len(u),1)),
                rank=values[50:,:,1],estimate=100*values[50:,:,0])


def main():
    x,y,ps=material()
    assert ps[:96]==[UNIVERSE[i] for i in KNOWN]
    names=reps('transfer')
    meta=table('24/context').set_index('dataset').loc[names].values
    u=torch.tensor(meta,dtype=torch.float32)
    graphs=pack([p.graph() for p in UNIVERSE])
    grid=pd.read_csv(OUT/'24/grid.csv.gz')
    assert len(grid)==20480
    ref=table('24/crossed')
    torch.manual_seed(INIT)
    model=Forecast().eval()
    model.context.fit_scale(x)
    baseline=bank(model,x,y,u,graphs)['joint']
    rows=[]
    memory={}
    for seed in SEEDS:
        for arm in ['A','D']:
            path=WORK/'replay24-v2'/f'{arm}_{seed}_18.npz'
            if not path.exists():
                path=WORK/'runs24-v2'/path.name
            pred,gen=restore(path)
            if arm=='A' and arm in memory:
                vectors=memory[arm]
            else:
                vectors=bank(pred,x,y,u,graphs)
                memory[arm]=vectors
            for i,d in enumerate(names):
                scores=grid[grid.dataset==d].sort_values('index')
                assert scores.program.tolist()==[p.code for p in UNIVERSE]
                observed=100*scores.hits.to_numpy()/scores.n.to_numpy()
                rand=np.random.default_rng(seedof((seed,d,'cross24'))).gumbel(size=(512,len(UNIVERSE)))
                offers=choose(rand,gen.probabilities(meta[i])[0])
                for variant in ['head','joint','graph','random']:
                    if variant=='head':
                        rank=vectors['rank'][i]
                        estimate=vectors['estimate'][i]
                    else:
                        rank=estimate=baseline[i] if variant=='random' else vectors[variant][i]
                    winners=offers[np.arange(len(offers)),rank[offers].argmax(1)]
                    chosen=observed[winners]
                    goal=observed[offers].max(1)
                    tau=kendalltau(rank,observed).statistic
                    rows.append(dict(dataset=d,arm=arm,seed=seed,readout=variant,
                            tau=tau if np.isfinite(tau) else 0.,mae=abs(observed-estimate).mean(),
                            pick=chosen.mean(),miss=(goal-chosen).mean(),
                            full=observed[rank.argmax()],distinct=len(np.unique(winners))))
                    if variant=='head':
                        orig=ref[(ref.arm==arm)&(ref.seed==seed)&(ref.dataset==d)]
                        assert np.isclose(chosen.mean(),orig['mean'].item(),atol=1.e-7,rtol=0.),(arm,d)
            print('queried',seed,arm,flush=True)
    raw=save('24/knn',rows)
    obs=raw.groupby(['dataset','arm','readout']).mean(numeric_only=True).reset_index()
    stats=obs.groupby(['arm','readout']).mean(numeric_only=True).drop(columns='seed').reset_index()
    print(save('24/knn_summary',stats).round(4).to_string(index=False))
    res=[]
    for arm in ('A','D'):
        for col in ['pick','tau','mae','full']:
            v=obs[obs.arm==arm].pivot(index='dataset',columns='readout',values=col)
            for b in ['head','graph','random']:
                res.append(dict(arm=arm,metric=col,left='joint',right=b,**contrast(v.joint,v[b])))
    save('24/knn_contrasts',res)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
