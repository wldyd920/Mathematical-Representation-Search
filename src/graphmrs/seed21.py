"""Test the effect of a real graph/score mapping using paired trained and shuffled weights."""
import sys
import time
from shared import WORK,np,pd,save,shafile,seedof
from data22 import fold22,order22
from predictor import initialize,predict,material,torch
from fit21 import CellPredictor,ARCH,assign,pack,cell_graph,fit_net,TASKS,tau
from scipy.stats import kendalltau
from threadpoolctl import threadpool_limits

D=WORK/'seed21'
D.mkdir(exist_ok=True)
SEEDS=list(range(2110,2130))
TYPES=['initial','true','shuffled']


def pretrain():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.22)
        torch.backends.cuda.matmul.allow_tf32=False
    raw=pd.read_csv(WORK/'cells_measured.csv',keep_default_na=False)
    x=pack([cell_graph(c) for c in raw.code],device)
    fold=assign(raw.path_group)
    y=raw[TASKS].to_numpy()
    for seed in SEEDS:
        ready=D/f'images_{seed}.csv'
        if ready.exists():
            continue
        k=seed%5
        tr=np.flatnonzero((fold!=k)&(fold!=(k+1)%5))
        va=np.flatnonzero(fold==(k+1)%5)
        assert set(tr).isdisjoint(va) and not (fold[np.r_[tr,va]]==k).any()
        info=[]
        for method in TYPES[1:]:
            begin=time.perf_counter()
            t=y.copy()
            if method=='shuffled':
                rng=np.random.default_rng(seedof(('score-shuffle',seed)))
                for ix in [tr,va]:
                    t[ix]=y[rng.permutation(ix)]
                    assert np.array_equal(np.sort(t[ix],axis=0),np.sort(y[ix],axis=0))
            dest=D/f'{method}_{seed}.pt'
            # The unused evaluation argument is the validation split. No test query is made.
            _,scores,epoch,active,trail=fit_net('dag',seed,x,t,tr,va,k,va,checkpoint=dest)
            info.append(dict(seed=seed,fold=k,method=method,epoch=epoch,validation_tau=tau(t[va],scores).mean(),
                         fit_seconds=active,total_seconds=time.perf_counter()-begin,sha=shafile(dest)))
            print('image',seed,k,method,round(info[-1]['total_seconds'],1),flush=True)
        tmp=ready.with_suffix('.part')
        pd.DataFrame(info).to_csv(tmp,index=False,float_format='%.12g')
        tmp.replace(ready)
    save('21/seed_images',pd.concat([pd.read_csv(D/f'images_{s}.csv') for s in SEEDS]))


def finetune():
    x,y,ps=material()
    folds=np.array([fold22(d) for d in order22()])
    for seed in SEEDS:
        dest=D/f'trial_{seed}.csv'
        if dest.exists():
            continue
        marker=D/f'images_{seed}.csv'
        if not marker.exists():
            print('finished available seeds, next',seed)
            break
        metadata=pd.read_csv(marker).set_index('method')
        trial=[]
        for method in TYPES:
            if method=='initial':
                torch.manual_seed(seed)
                m=CellPredictor(*ARCH['dag'])
                state=m.enc.state_dict()
            else:
                src=D/f'{method}_{seed}.pt'
                assert metadata.loc[method,'sha']==shafile(src)
                w=torch.load(src,map_location='cpu',weights_only=True)
                state={k[4:]:v for k,v in w.items() if k.startswith('enc.')}
            for k in range(5):
                tr,te=np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
                pred=initialize(tr,'dag',encoder_state=state)
                estimate=predict(pred,x[te],ps)
                for idx,s in zip(te,estimate):
                    for group,j in [('new',slice(96,None)),('seen',slice(0,96))]:
                        a=y[idx,j,0].numpy()
                        r=s[j,1]
                        win=r.argmax()
                        rank=kendalltau(a,r).statistic
                        trial.append(dict(seed=seed,image_fold=seed%5,method=method,fold=k,
                                   dataset=order22()[idx],group=group,program=ps[j][win].code,
                                   accuracy=100*float(a[win]),mae=100*abs(s[j,0]-a).mean(),
                                   tau=rank if np.isfinite(rank) else 0.))
            print('series',seed,method,flush=True)
        tmp=dest.with_suffix('.part')
        pd.DataFrame(trial).to_csv(tmp,index=False,float_format='%.12g')
        tmp.replace(dest)


def crossed(delta):
    # Sample sources once for every seed and seeds once for every source within a draw.
    rng=np.random.default_rng(212900)
    values=delta.to_numpy()
    blocks=[np.flatnonzero(delta.index.to_numpy()%5==k) for k in range(5)]
    assert values.shape==(20,50) and all(len(ix)==4 for ix in blocks)
    data=[]
    for _ in range(20):
        seed=np.hstack([rng.choice(k,size=(500,4),replace=True) for k in blocks])
        source=rng.integers(50,size=(500,50))
        data.extend(values[seed[:,:,None],source[:,None,:]].mean(axis=(1,2)))
    lo975,lo,hi,hi975=np.quantile(data,[.0125,.025,.975,.9875])
    d=values.mean(1)
    return dict(mean=values.mean(),lo=lo,hi=hi,lo975=lo975,hi975=hi975,
            seed_wins=(d>1.e-8).sum(),seed_min=d.min(),seed_max=d.max(),
            task_wins=(values.mean(0)>1.e-8).sum())


def report():
    df=save('21/seed_trials',pd.concat([pd.read_csv(D/f'trial_{s}.csv') for s in SEEDS]))
    assert len(df)==6000 and not df.duplicated(['seed','method','group','dataset']).any()
    save('21/seed_results',df.groupby(['group','seed','method'])[['accuracy','mae','tau']].mean().reset_index())
    rows=[]
    for key in ['new','seen']:
        for metric in ['accuracy','mae','tau']:
            v=df[df.group==key].pivot(index=['seed','dataset'],columns='method',values=metric)
            for ctrl in ['initial','shuffled']:
                d=(v['true']-v[ctrl]).unstack('dataset')
                rows.append(dict(group=key,metric=metric,control=ctrl,pretrained=v['true'].mean(),
                       reference=v[ctrl].mean(),**crossed(d)))
    a=save('21/seed_summary',rows)
    print(a[a.metric=='accuracy'].round(4).to_string(index=False))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        {'pretrain':pretrain,'finetune':finetune,'report':report}[sys.argv[1]]()
