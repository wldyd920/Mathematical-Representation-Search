"""Source-cross-fitted recommendation, no candidate fit used as a feature."""
import argparse
import time
from shared import WORK,OUT,table,save,np,pd,get_file
from predictor import initialize,predict,material,torch
from inference import contrast
from data22 import order22,fold22
from programs import panels
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor
from scipy.stats import kendalltau
from threadpoolctl import threadpool_limits

MODES=['dag','blind','regression','set','paper','cell_init','boost','extra','fixed','tabicl']
D=WORK/'oof22-v2'
D.mkdir(exist_ok=True)
CKPT='tabicl-regressor-v2-20260212.ckpt'


def tabreg(a,y,b):
    from tabicl import TabICLRegressor
    path=get_file(CKPT,'https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/'+CKPT,
                  '0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.26)
    model=TabICLRegressor(n_estimators=2,batch_size=1,model_path=str(path),
         allow_auto_download=False,device=device,n_jobs=1,random_state=2222,
         offload_mode='cpu',use_amp=False)
    model.fit(a,y)
    if device!='cuda':
        return model.predict(b)
    # Pace the local evaluation only. No change to attention, outputs or system clocks.
    from time import perf_counter
    last=[perf_counter()]
    def pace(module,inputs,output):
        if perf_counter()-last[0]>.14:
            torch.cuda.synchronize()
            dt=perf_counter()-last[0]
            time.sleep(min(.85,1.6*dt))
            last[0]=perf_counter()
    hook=torch.nn.modules.module.register_module_forward_hook(pace)
    try:
        return model.predict(b)
    finally:
        hook.remove()


def flat(mode,x,y,ps,train,test):
    f=np.row_stack([p.features() for p in ps])
    n=len(ps)
    def design(z,cut):
        return np.hstack((np.repeat(z,cut,axis=0),np.tile(f[:cut],(len(z),1))))
    a=design(x[train],96)
    b=design(x[test],n)
    v=y[train,:96,0].reshape(-1)
    if mode=='boost':
        m=CatBoostRegressor(iterations=350,depth=6,learning_rate=.08,thread_count=2,
                            random_seed=2222,verbose=False,allow_writing_files=False)
        out=m.fit(a,v).predict(b,thread_count=2)
    elif mode=='extra':
        out=ExtraTreesRegressor(n_estimators=180,random_state=2222,n_jobs=2).fit(a,v).predict(b)
    elif mode=='fixed':
        average=v.reshape(-1,96).mean(0)
        # For entirely unseen pairs, use the training mean for that head plus
        # the two single-arm deviations. This does not use data descriptors.
        unseen=np.array([np.mean([average[i*4+p.head] for i in p.paths]) for p in ps[96:]])
        out=np.tile(np.r_[average,unseen],len(test))
    elif mode=='tabicl':
        out=tabreg(a,v,b)
    pred=np.full((len(test),n,4),np.nan)
    pred[:,:,0]=out.reshape(len(test),n).clip(0,1)
    pred[:,:,1]=out.reshape(len(test),n)
    return pred


def run(modes):
    x,y,ps=material()
    folds=np.array([fold22(d) for d in order22()])
    for k in range(5):
        tr,te=np.where(folds!=k)[0],np.where(folds==k)[0]
        for mode in modes:
            path=D/(mode+str(k)+".npz")
            if path.exists():
                continue
            t0=time.perf_counter()
            if mode in ('boost','extra','fixed','tabicl'):
                pred=flat(mode,x.numpy(),y.numpy(),ps,tr,te)
            else:
                model=initialize(tr,mode)
                pred=predict(model,x[te],ps)
            assert np.isfinite(pred[:,:,:2]).all()
            elapsed=time.perf_counter()-t0
            print(mode,k,round(elapsed,2),flush=True)
            np.savez_compressed(path,pred=pred,te=te,elapsed=elapsed)
            if mode=='tabicl':
                time.sleep(min(15,.4*elapsed))


def assess():
    x,y,ps=material()
    y=y.numpy()
    raw,bytask,timing=[],[],[]
    for mode in MODES:
        for k in range(5):
            with np.load(D/(mode+str(k)+'.npz')) as z:
                timing.append(dict(model=mode,fold=k,wall=float(z['elapsed'])))
                for idx,r in zip(z['te'],z['pred']):
                    d=order22()[idx]
                    assert fold22(d)==k
                    for p,row in zip(ps,r):
                        raw.append(dict(model=mode,dataset=d,program=p.code,
                                   estimated=row[0],score=row[1],log_seconds=row[2],log_bytes=row[3]))
                    for key,sl in [('seen',slice(0,96)),('new',slice(96,None))]:
                        pred=r[sl]
                        actual=y[idx,sl]
                        win=int(pred[:,1].argmax())
                        tau=kendalltau(actual[:,0],pred[:,1]).statistic
                        bytask.append(dict(model=mode,fold=k,dataset=d,group=key,
                           mae=100*np.mean(abs(actual[:,0]-pred[:,0])),
                           loss=100*(actual[:,0].max()-actual[win,0]),
                           accuracy=100*actual[win,0],oracle=100*actual[:,0].max(),
                           tau=float(tau) if np.isfinite(tau) else 0,
                           time_factor=np.median(np.exp(abs(pred[:,2]-actual[:,1]))),
                           bytes_factor=np.median(np.exp(abs(pred[:,3]-actual[:,2]))),
                           selected=ps[sl][win].code))
    save('22/run_times',timing)
    df=save('22/paired',bytask)
    pd.DataFrame(raw).to_csv(OUT/'22/forecasts.csv.gz',index=False,float_format='%.12g',
                        lineterminator='\n',compression=dict(method='gzip',mtime=0,compresslevel=5))
    summary=df.groupby(['group','model']).agg(
        accuracy=('accuracy','mean'),mae=('mae','mean'),loss=('loss','mean'),tau=('tau','mean'),
        time_factor=('time_factor','median'),feature_storage_factor=('bytes_factor','median')).reset_index()
    print(save('22/summary',summary).round(4).to_string(index=False))
    contrasts=[]
    for g in ('new','seen'):
        for key in ('accuracy','mae','tau'):
            z=df[df.group==g].pivot(index='dataset',columns='model',values=key)
            for mode in MODES[1:]:
                contrasts.append(dict(group=g,metric=key,left='dag',right=mode,**contrast(z.dag,z[mode])))
    q=save('22/contrasts',contrasts)
    print(q[(q.group=='new')&(q.metric=='accuracy')&(q.right=='blind')].to_string(index=False))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',nargs='+',choices=MODES+['assess'])
    args=a.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if 'assess' in args.mode:
            assess()
        else:
            run(args.mode)
