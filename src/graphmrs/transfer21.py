"""Matched initial encoders and supervised checkpoints, same downstream initialization."""
import sys
import time
from shared import WORK,np,pd,save,table,shafile
from data22 import fold22,order22
from predictor import initialize,predict,material,torch
from fit21 import CellPredictor,BASE,SEEDS,ARCH
from inference import contrast
from threadpoolctl import threadpool_limits
from scipy.stats import kendalltau

D=WORK/'transfer21'
D.mkdir(exist_ok=True)
MODES=['dag','regression']


def encoder(seed,fold):
    if fold<0:
        torch.manual_seed(seed)
        model=CellPredictor(*ARCH['dag'])
        return model.enc.state_dict()
    state=torch.load(BASE/f'dag_{fold}_{seed}.pt',map_location='cpu',weights_only=True)
    return {k[4:]:v for k,v in state.items() if k.startswith("enc.")}


def perform(mode):
    x,y,ps=material()
    folds=np.array([fold22(d) for d in order22()])
    reports=[]
    for seed in SEEDS:
        for source in range(-1,5):
            start=time.perf_counter()
            state=encoder(seed,source)
            for k in range(5):
                dest=D/f'{mode}-{seed}-{source}-{k}.npz'
                train,test=np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
                assert len(train)==40 and len(test)==10
                if not dest.exists():
                    m=initialize(train,mode,encoder_state=state)
                    out=predict(m,x[test],ps)
                    assert np.isfinite(out).all()
                    tmp=dest.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,out=out,te=test)
                    tmp.replace(dest)
                with np.load(dest,allow_pickle=False) as z:
                    assert np.array_equal(z['te'],test)
                    out=z['out']
                if mode=='dag' and seed==2101 and source==0:
                    with np.load(WORK/'oof22-v2'/f'cell_init{k}.npz',allow_pickle=False) as orig:
                        assert np.array_equal(orig['pred'],out)
                for a,(idx,pred) in enumerate(zip(test,out)):
                    for group,j in [('new',slice(96,None)),('seen',slice(0,96))]:
                        obs=y[idx,j,0].numpy()
                        s=pred[j,1]
                        ix=s.argmax()
                        rank=kendalltau(obs,s).statistic
                        reports.append(dict(mode=mode,seed=seed,image_fold=source,dataset=order22()[idx],
                             fold=k,group=group,accuracy=100*float(obs[ix]),program=ps[j][ix].code,
                             tau=rank if np.isfinite(rank) else 0.,mae=100*np.mean(abs(pred[j,0]-obs))))
            print(mode,seed,source,round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(reports).to_csv(D/(mode+'.csv'),index=False,float_format='%.12g')


def report():
    df=save('21/transfer',pd.concat([pd.read_csv(D/(m+'.csv')) for m in MODES]))
    assert len(df)==2*2*6*50*2
    all_means,raw=[],[]
    for m in MODES:
        for group in ('new','seen'):
            t=df[(df['mode']==m)&(df.group==group)]
            for metric in ('accuracy','tau','mae'):
                z=t.pivot(index=['dataset','seed'],columns='image_fold',values=metric)
                assert z.shape==(100,6)
                a=z[-1].groupby(level=0).mean()
                b=z[list(range(5))].mean(1).groupby(level=0).mean()
                all_means.append(dict(mode=m,group=group,metric=metric,
                        initial=a.mean(),pretrained=b.mean(),**contrast(b,a)))
                for seed,rows in z.groupby(level=1):
                    for source in range(5):
                        raw.append(dict(mode=m,group=group,metric=metric,seed=seed,
                                 image_fold=source,delta=(rows[source]-rows[-1]).mean()))
    ratios=save('21/transfer_by_checkpoint',raw)
    result=save('21/transfer_summary',all_means)
    print(result.iloc[:,:9].round(4).to_string(index=False))
    base=table('22/paired').query("model=='cell_init'")
    initial=df.query("mode=='dag' and seed==2101 and image_fold==0")
    comp=base.merge(initial,on=['dataset','group'],validate='one_to_one')
    assert len(comp)==100 and comp.selected.eq(comp.program).all()
    assert np.allclose(comp.accuracy_x,comp.accuracy_y,atol=2.e-5)


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if sys.argv[1]=='report':
            report()
        else:
            assert sys.argv[1] in MODES
            perform(sys.argv[1])
