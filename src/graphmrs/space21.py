"""Exploratory: measure quality of the pooled code without any learned output head."""
from shared import WORK,OUT,save,np,pd
from fit21 import BASE,SEEDS,TASKS,ARCH,CellPredictor,cell_graph,pack,assign,torch,index,tau
from threadpoolctl import threadpool_limits
from cells20 import OPS

K=16
METHODS=['dag','adj','set','random_dag','slot']


def neighbors(z,y,tr,te,k=K):
    """Fractional boundary weighting, including a reference with many exact ties."""
    out=[]
    v=z[tr]
    n2=np.einsum('ij,ij->i',v,v)
    for i in range(0,len(te),192):
        u=z[te[i:i+192]]
        dist=np.round(np.maximum(0,np.einsum('ij,ij->i',u,u)[:,None]+n2-2*(u@v.T)),9)
        edge=np.partition(dist,k-1,axis=1)[:,k-1,None]
        w=(dist<edge).astype('f8')
        at=dist==edge
        left=k-w.sum(1,keepdims=True)
        assert np.all((left>0)&(left<=at.sum(1,keepdims=True)))
        w+=at*(left/at.sum(1,keepdims=True))
        assert np.allclose(w.sum(1),k)
        out.append(w@y[tr]/k)
    return np.vstack(out)


def check():
    rng=np.random.default_rng(2171)
    x=rng.integers(0,3,size=(41,5)).astype(float)
    y=rng.normal(size=(len(x),3))
    tr,te=np.arange(35),np.arange(35,41)
    z=neighbors(x,y,tr,te)
    manual=[]
    for i in te:
        d=((x[i]-x[tr])**2).sum(1)
        t=sorted(d)[K-1]
        manual.append((y[tr[d<t]].sum(0)+(K-(d<t).sum())*y[tr[d==t]].mean(0))/K)
    assert np.allclose(z,manual,atol=1.e-12)
    assert np.allclose(z,neighbors(x,y,tr[::-1],te))
    assert np.allclose(neighbors(x*0,y,tr,te),y[tr].mean(0))


def encode(name,seed,fold,data):
    torch.manual_seed(seed)
    clf=CellPredictor(*ARCH['dag' if name=='random_dag' else name])
    if name!='random_dag':
        path=BASE/f'{name}_{fold}_{seed}.pt'
        clf.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    # Parameters are promoted only for the post hoc embedding/neighbor query.
    enc=clf.enc.double().eval()
    with torch.no_grad():
        chunks=[enc(*index(data,slice(i,i+512))) for i in range(0,len(data[0]),512)]
    z=torch.cat(chunks).numpy()
    assert z.shape==(15625,32) and np.isfinite(z).all()
    return z


def run():
    check()
    x=pd.read_csv(WORK/'cells_measured.csv',keep_default_na=False)
    codes=x.code.to_list()
    fold=assign(x.path_group.to_numpy())
    y=x[TASKS].to_numpy()
    slot=np.array([[int(c==op) for c in code for op in OPS.values()] for code in codes],float)
    ids,meta,adj=pack([cell_graph(c) for c in codes])
    graphs=ids,meta.double(),adj
    random={s:encode('random_dag',s,0,graphs) for s in SEEDS}
    data={'cell_id':x.cell_id,'fold':fold}
    rows=[]
    for name in METHODS:
        pred=np.zeros_like(y)
        for k in range(5):
            tr=np.flatnonzero((fold!=k)&(fold!=(k+1)%5))
            te=np.flatnonzero(fold==k)
            assert set(x.path_group.values[tr]).isdisjoint(x.path_group.values[te])
            responses=[]
            for seed in SEEDS if name!='slot' else [None]:
                z=slot if name=='slot' else random[seed] if name=='random_dag' else encode(name,seed,k,graphs)
                responses.append(neighbors(z,y,tr,te))
            v=np.mean(responses,axis=0)
            pred[te]=v
            t=tau(y[te],v)
            for j,task in enumerate(TASKS):
                hit=te[v[:,j].argmax()]
                rows.append(dict(model=name,fold=k,task=task,n=len(te),k=K,
                       tau=t[j],mae=np.mean(abs(v[:,j]-y[te,j])),regret=y[te,j].max()-y[hit,j]))
            print(name,k,round(t.mean(),4),flush=True)
        for j,key in enumerate(TASKS):
            data[name+'_'+key]=pred[:,j]
    df=save('21/knn_folds',rows)
    report=df.groupby('model')[['tau','mae','regret']].mean().reset_index()
    pd.DataFrame(data).to_csv(OUT/'21/knn_predictions.csv.gz',index=False,float_format='%.17g',
                     lineterminator='\n',compression=dict(method='gzip',compresslevel=5,mtime=0))
    print(save('21/knn_summary',report).round(5).to_string(index=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
