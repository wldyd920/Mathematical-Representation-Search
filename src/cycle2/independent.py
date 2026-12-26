"""Independent evaluation with frozen policies; chunked evaluation for shared features."""
from bank import np,pd,OUT,ROOT,W,labels,score,features,kernel,read,save,time,hashlib,requests
from holdout import TASKS,TEST
from local import fit_score
from model import choose,describe
from structure import quadratic
from search import dot,accuracy,ci
import io,sys
def public():
    df=pd.read_csv(ROOT/'results/phase11/reference_sources.csv').set_index('method')
    ref=pd.DataFrame(index=list(TASKS))
    for name in ['HC2','MR-Hydra']:
        p=TEST/(name+'.csv')
        if not p.exists():
            r=requests.get(df.loc[name,'url'],timeout=40)
            r.raise_for_status()
            p.write_bytes(r.content)
        data=p.read_bytes()
        assert hashlib.sha256(data).hexdigest()==df.loc[name,'sha256']
        ref[name]=100*pd.read_csv(io.BytesIO(data),index_col=0)['0']
    assert ref.notna().all().all()
    return ref
def task(d):
    info=pd.read_csv(OUT/'held_files.csv').set_index('file')
    def get(split):
        p=TEST/f'{d}_{split}.ts'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==info.loc[p.name,'sha256']
        return read(p)
    start=time.perf_counter()
    x,y=get('TRAIN')
    mask,poly,alpha,n=choose(x,y)
    end=time.perf_counter()
    Y=labels(y)
    a,cuts=features(x)
    k=[];trans=[]
    for u in a:
        K,_,mu,inv=kernel(u,u[:1])
        k.append(K);trans.append(((u-mu)*inv,mu,inv))
    del a
    k=np.stack(k)
    v,z=get('TEST')
    assert set(z)<=set(y)
    val=np.searchsorted(np.unique(y),z)
    L=np.empty((10,len(z),len(y)))
    for i in range(0,len(z),96):
        b,_=features(v[i:i+96],cuts)
        for ix,(U,mu,inv) in enumerate(trans):
            L[ix,i:i+len(b[ix])]=((b[ix]-mu)*inv)@U.T
    after=time.perf_counter()
    inputs={a.tobytes() for a in x}
    overlap=sum(a.tobytes() in inputs for a in v)
    out=dict(dataset=d,train=len(y),test=len(z),length=x.shape[1],overlap=overlap,mask=mask,
       branches='+'.join(describe(mask,poly,alpha)['branches']),poly=poly,alpha=alpha,proposals=n)
    settings=dict(MRS=(mask,poly,alpha),local=(mask,0,.1),local01=(mask,0,.01),
                  mix=(33,0,.1),all=(1023,0,.1),all01=(1023,0,.01))
    for label,(m,p,a) in settings.items():
        K=dot(W[m-1],k);B=dot(W[m-1],L)
        if p:K,B=quadratic(K,B)
        out[label]=accuracy(score(K,B,Y,a),val)
    prep=time.perf_counter()
    pred,_=fit_score(x,y,v,'multi')
    out.update(B11=100*(pred==z).mean(),choose_s=end-start,features_s=after-end,
               solve_s=prep-after,original_s=time.perf_counter()-prep)
    return out
def summarize():
    raw=pd.read_csv(OUT/'held_local.csv').set_index('dataset')
    assert list(raw.index)==list(TASKS)
    df=raw.join(public())
    save(df.reset_index(),'independent')
    rows=[]
    for name in ['MRS','B11','local','local01','mix','all','all01','HC2','MR-Hydra']:
        delta=df.MRS-df[name]
        lo,hi=ci(delta)
        rows.append(dict(method=name,accuracy=df[name].mean(),mrs_gain=delta.mean(),low=lo,high=hi,
           wins=sum(delta>1e-6),ties=sum(abs(delta)<=1e-6),losses=sum(delta< -1e-6),
           clean_gain=delta[df.overlap==0].mean()))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    save(rows,'independent_summary')
if __name__=='__main__':
    if 'summarize' not in sys.argv:
        out=[]
        for d in TASKS:
            r=task(d)
            print(d,r['mask'],r['poly'],r['alpha'],round(r['MRS'],2),round(r['B11'],2),round(r['features_s'],1),flush=True)
            out.append(r)
            save(out,'held_local')
    summarize()
