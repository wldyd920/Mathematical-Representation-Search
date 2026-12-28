"""Fixed-budget cell representation study (Syne Tune NB201 public score proxy)."""
import os
import sys
import time
from collections import Counter
from shared import np, pd, WORK, save, table, seedof, shafile
from graph import cell_graph, pack, index, CellPredictor, torch, F
from cells20 import OPS, EDGES, PATHS
from scipy.stats import kendalltau, rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor

TASKS=['cifar10','cifar100','ImageNet16-120']
ARCH={'dag':('dag','euclid'), 'set':('set','euclid'), 'adj':('adj','euclid'),
      'poincare':('dag','poincare'), 'product':('dag','product')}
SEEDS=(2101,2102)
TREES=['slot_cat','path_et','count_et']
BASE=WORK/'fit21'
BASE.mkdir(exist_ok=True)
BATCH=384


def assign(groups):
    """Assign whole groups by descending size using only architecture syntax."""
    counts=Counter(groups)
    size=np.zeros(5,dtype=int)
    fold={}
    for g,n in sorted(counts.items(),key=lambda p:(-p[1],seedof(p[0]))):
        k=int(size.argmin())
        fold[g]=k
        size[k]+=n
    return np.array([fold[g] for g in groups])


def tree_features(code):
    count=[code.count(c) for c in OPS.values()]
    onehot=[int(c==op) for c in code for op in OPS.values()]
    features=[]
    # GRAF-inspired topology descriptors. No validation accuracy, cost or cell ID.
    for v in (0,1,2,3):
        for op in OPS.values():
            features.extend([sum(c==op and i==v for c,(i,j) in zip(code,EDGES)),
                             sum(c==op and j==v for c,(i,j) in zip(code,EDGES))])
    for subset in ('absp','abs','ab','bp','ap','b','p','s','a'):
        lengths=[len(path) for path in PATHS if all(code[i] in subset for i in path)]
        features.extend([len(lengths),min(lengths,default=0),max(lengths,default=0)])
    return [onehot,features+count,count]


def tau(y,s):
    return np.array([kendalltau(a,b).statistic if np.ptp(b)>0 else 0.
                     for a,b in zip(y.T,s.T)])


def scaled(y):
    return (rankdata(y,axis=0)-.5)/len(y)*2-1


def calibrate(raw_val,true_val,raw_test):
    return np.stack([IsotonicRegression(out_of_bounds='clip').fit(x,y).predict(z)
                     for x,y,z in zip(raw_val.T,true_val.T,raw_test.T)],axis=1)


def infer(model,data):
    with torch.no_grad():
        model.eval()
        return torch.cat([model(*index(data,slice(i,i+512)))
                          for i in range(0,len(data[0]),512)]).cpu().numpy()


def fit_net(name,seed,graphs,y,train,val,k,test,checkpoint=None):
    torch.manual_seed(seed)
    device=graphs[0].device
    model=CellPredictor(*ARCH[name]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.00015)
    target=torch.tensor(scaled(y[train]),dtype=torch.float32,device=device)
    gd=index(graphs,train)
    gv=index(graphs,val)
    rng=np.random.default_rng(seed)
    state,best,epoch0=None,-np.inf,-1
    compute=0.
    trail=[]
    for epoch in range(1,31):
        start=time.perf_counter()
        model.train()
        order=rng.permutation(len(train))
        for batch in range(0,len(train),BATCH):
            idx=torch.as_tensor(order[batch:batch+BATCH],device=device)
            pred=model(*index(gd,idx))
            t=target[idx]
            delta=t-t.roll(1,0)
            margins=pred-pred.roll(1,0)
            rank=(F.softplus(-4*margins*delta.sign())*delta.abs()).mean()
            loss=F.smooth_l1_loss(pred,t,beta=.2)+.25*rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        sched.step()
        pred=infer(model,gv)
        if not np.all(np.isfinite(pred)):
            raise ArithmeticError((name,seed,k,epoch))
        score=float(tau(y[val],pred).mean())
        if score>best:
            best,epoch0=score,epoch
            state={n:v.detach().cpu().clone() for n,v in model.state_dict().items()}
        dt=time.perf_counter()-start
        trail.append((epoch,score,dt))
        compute+=dt
        if device.type=='cuda':
            # Cooperative pauses between small epochs. No global GPU settings changed.
            time.sleep(dt*1.35)
    model.load_state_dict(state)
    torch.save(state,checkpoint if checkpoint is not None else BASE/f'{name}_{k}_{seed}.pt')
    out=infer(model,index(graphs,test))
    return out,infer(model,gv),epoch0,compute,np.asarray(trail)


def fit_tree(name,seed,features,y,train,val,test):
    start=time.perf_counter()
    x=features[TREES.index(name)]
    t=scaled(y[train])
    if name=='slot_cat':
        outs=[]
        for j in range(3):
            m=CatBoostRegressor(iterations=500,depth=6,learning_rate=.08,verbose=False,
                      allow_writing_files=False,random_seed=seed,thread_count=2)
            m.fit(x[train],t[:,j])
            outs.append(m.predict(x[np.r_[test,val]],thread_count=2))
        pred=np.stack(outs,axis=1)
    else:
        m=ExtraTreesRegressor(n_estimators=240,random_state=seed,n_jobs=2,min_samples_leaf=1)
        m.fit(x[train],t)
        pred=m.predict(x[np.r_[test,val]])
    return pred[:len(test)],pred[len(test):],500 if name=='slot_cat' else 240,time.perf_counter()-start,np.empty((0,3))


def main():
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() and not os.getenv('MRS_CPU') else 'cpu'
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.22)
        torch.backends.cuda.matmul.allow_tf32=False
    frame=pd.read_csv(WORK/'cells_measured.csv',keep_default_na=False)
    assert (frame.code==table("20/cells").code).all()
    fold=assign(frame.path_group)
    graphs=pack([cell_graph(c) for c in frame.code],device)
    features=[np.array(a,dtype='f4') for a in zip(*(tree_features(c) for c in frame.code))]
    y=frame[TASKS].to_numpy()
    stats,curves=[],[]
    print('device',device,'folds',np.bincount(fold),flush=True)
    for k in range(5):
        test=np.where(fold==k)[0]
        val=np.where(fold==(k+1)%5)[0]
        train=np.where((fold!=k)&(fold!=(k+1)%5))[0]
        assert set(frame.path_group[test]).isdisjoint(frame.path_group[np.r_[train,val]])
        for name in list(ARCH)+TREES:
            for seed in SEEDS:
                dest=BASE/f'{name}_{k}_{seed}.npz'
                if not dest.exists():
                    t0=time.perf_counter()
                    if name in ARCH:
                        out,v,steps,active,trail=fit_net(name,seed,graphs,y,train,val,k,test)
                    else:
                        out,v,steps,active,trail=fit_tree(name,seed,features,y,train,val,test)
                    yh=calibrate(v,y[val],out)
                    dt=time.perf_counter()-t0
                    tmp=dest.with_suffix('.temp.npz')
                    np.savez_compressed(tmp,score=out,pred=yh,idx=test,steps=steps,dt=dt,
                             active=active,trail=trail,val_tau=tau(y[val],v))
                    tmp.replace(dest)
                with np.load(dest,allow_pickle=False) as r:
                    assert np.array_equal(r["idx"],test)
                    stats.append(dict(fold=k,model=name,seed=seed,selected=int(r['steps']),
                              elapsed=float(r['dt']),fit_active=float(r['active']),
                              val_tau=float(r['val_tau'].mean()),device=device if name in ARCH else "cpu"))
                    for ep,score,sec in r['trail']:
                        curves.append(dict(fold=k,model=name,seed=seed,epoch=int(ep),
                                          val_tau=score,active=sec))
                    print(k,name,seed,round(stats[-1]['val_tau'],4),round(stats[-1]['elapsed'],1),
                          flush=True)
    save("21/runs",stats)
    save("21/learning",curves)
    if device=='cuda':
        print('peak allocated MiB',torch.cuda.max_memory_allocated()/2**20)


if __name__=='__main__':
    main()
