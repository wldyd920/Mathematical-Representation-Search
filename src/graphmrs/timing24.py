"""Post hoc cost of scoring and actually fitting one or sixteen frozen programs."""
import time
import sys
from shared import WORK,OUT,save,table,np,pd,seedof,digest
from feedback import restore,rank_offer,SEEDS
from policy import UNIVERSE,CODES
from data22 import stage_split,describe,reps
from execute import warm,TrialBank
from threadpoolctl import threadpool_limits
import torch

D=WORK/'timing24-v2'
D.mkdir(exist_ok=True)


def trial(model,x,y,q,key,budget):
    start=time.perf_counter()
    c0=time.process_time()
    z=describe(x,y)
    ids,order,_,_=rank_offer(*model,z,key)
    last=time.perf_counter()
    bench=TrialBank(x,y,q)
    responses=[]
    for i in ([ids[order[0]]] if budget==1 else ids):
        labels,stats=bench.fit_one(UNIVERSE[i])
        responses.append((CODES[i],labels))
    end=time.perf_counter()
    cpu=time.process_time()-c0
    return dict(wall=end-start,process=cpu,decide=last-start,execute=end-last),ids,order,responses


def run():
    locked=table('24/choices').query("arm=='D' and experience==18")
    models={}
    for s in SEEDS:
        path=WORK/'replay24-v2'/f'D_{s}_18.npz'
        if not path.exists():
            path=WORK/'runs24-v2'/path.name
        models[s]=restore(path)
    warm()
    for d in reps('transfer'):
        dest=D/(d+'.csv')
        if dest.exists():
            continue
        x,y,q,t,_=stage_split(d)
        rows=[]
        for s in SEEDS:
            ref=locked[(locked.seed==s)&(locked.dataset==d)].iloc[0]
            key=seedof(('transfer',s,d))
            first=seedof(('order_timing',d,s))%2
            for slot,budget in enumerate([16,1] if first else [1,16]):
                charge,ids,order,response=trial(models[s],x,y,q,key,budget)
                assert list(ids)==list(map(int,ref.proposal_ids.split('-')))
                assert CODES[ids[order[0]]]==ref.program
                for code,labels in response:
                    rows.append(dict(dataset=d,seed=s,slot=slot,budget=budget,program=code,
                            selected=int(code==ref.program),hits=int((labels==t).sum()),n=len(t),
                            pred_hash=digest(labels.astype('<i8').tobytes()),**charge))
        tmp=dest.with_suffix('.part')
        pd.DataFrame(rows).to_csv(tmp,index=False,float_format='%.12g')
        tmp.replace(dest)
        print('measured',d,flush=True)


def report():
    data=pd.concat([pd.read_csv(D/(d+'.csv')) for d in reps('transfer')],ignore_index=True)
    grid=pd.read_csv(OUT/'24/grid.csv.gz')
    check=data.merge(grid[['dataset','program','pred_hash','hits','n']],on=['dataset','program'],
                how='inner',validate='many_to_one',suffixes=('_measured','_grid'))
    assert len(check)==len(data)==20*3*17
    for k in ['pred_hash','hits','n']:
        assert check[k+'_measured'].eq(check[k+'_grid']).all()
    save('24/timing_predictions',data[['dataset','seed','budget','program','hits','n','pred_hash']])
    runs=[]
    for (d,seed,budget),group in data.groupby(['dataset','seed','budget']):
        assert len(group)==budget and group.selected.sum()==1
        r=group.iloc[0]
        runs.append(dict(dataset=d,seed=seed,budget=budget,slot=r.slot,wall=r.wall,
              process=r.process,decide=r.decide,execute=r.execute,
              selected=100*group[group.selected==1].hits.item()/r.n,upper=100*group.hits.max()/r.n))
    runs=save('24/timing',runs)
    task=runs.groupby(['dataset','budget'])[['wall','process','decide','execute']].median().unstack()
    out=pd.DataFrame(index=task.index)
    for metric in ['wall','process','decide','execute']:
        for b in [1,16]:
            out[metric+str(b)]=task[metric,b]
        if metric in ('wall','process'):
            out[metric+'_ratio']=task[metric,16]/task[metric,1]
    score=runs[runs.budget==16].groupby('dataset')[['selected','upper']].mean()
    out=out.join(score)
    out['gap']=out.upper-out.selected
    save('24/timing_by_task',out.reset_index())
    stats=[]
    rnd=np.random.default_rng(24005)
    idx=rnd.integers(len(out),size=(10000,len(out)))
    for col in out:
        a=out[col].to_numpy()
        f=np.mean if col in ('selected','upper','gap') else np.median
        assert np.isfinite(a).all()
        lo,hi=np.quantile(f(a[idx],axis=1),[.025,.975])
        stats.append(dict(metric=col,estimate=f(a),lo=lo,hi=hi,min=min(a),max=max(a)))
    print(save('24/timing_summary',stats).round(4).to_string(index=False))
    print('all hashes match',len(check),'all faster',sum(out.wall_ratio>1))


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if 'run' in sys.argv:
            run()
        if 'report' in sys.argv:
            report()
