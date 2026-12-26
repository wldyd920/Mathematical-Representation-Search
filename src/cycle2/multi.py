"""Independent multichannel experiment. Label selection uses training data only."""
from bank import np,pd,OUT,labels,score,save,time,hashlib
from local import Local
from search import press,ci
from structure import quadratic
from uea import IDS,TEST
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler

ALPHAS=(1.e-5,.0001,.001,.01,.1)
def load(d,part):
    f=TEST/(d+'_'+part+'.ts')
    hashes=pd.read_csv(OUT/'uea_files.csv').set_index('file').sha256
    assert hashlib.sha256(f.read_bytes()).hexdigest()==hashes[f.name]
    lines=f.read_text(encoding='latin1').lower().split('@data')[-1].strip().splitlines()
    rows=[a.split(':') for a in lines if a.strip() and not a.startswith('#')]
    x=np.array([[np.fromstring(z,sep=',') for z in row[:-1]] for row in rows])
    assert x.ndim==3 and np.isfinite(x).all() and x.shape[2]>=10
    return x,np.array([row[-1].strip() for row in rows])

def channelgrams(x,v):
    k=0.;l=0.
    for i in range(x.shape[1]):
        t=Local('multi').fit(x[:,i])
        z=t.transform(x[:,i]).astype(float)
        s=StandardScaler()
        a=s.fit_transform(z)
        b=s.transform(t.transform(v[:,i]).astype(float))
        k+=a@a.T;l+=b@a.T
    return k,l
def summary(x):
    n,c,w=x.shape
    mu=x.mean(2)
    sd=x.std(2)
    norm=(x-mu[:,:,None])/np.maximum(1.e-8,sd[:,:,None])
    a,b=np.triu_indices(c,k=1)
    return np.hstack([mu,sd,x.min(2),x.max(2),np.diff(x,axis=2).std(2),
                      (norm@norm.transpose(0,2,1))[:,a,b]/w])
def simple(x,v):
    s=StandardScaler()
    a=s.fit_transform(x.reshape(len(x),-1))
    b=s.transform(v.reshape(len(v),-1))
    return a@a.T,b@a.T
def normalized(pair):
    k,l=pair
    scale=max(np.trace(k)/len(k),1.e-12)
    return k/scale,l/scale
def risk(k,y):
    # Same deletion residuals as press() with one shared eigensystem.
    lam,u=eigh(k,check_finite=False)
    ut1=u.sum(0);uty=u.T@y
    result=[]
    for a in ALPHAS:
        inv=1/(lam+a*len(k))
        v=u@(inv*ut1)
        ry=u@(inv[:,None]*uty)
        py=ry-v[:,None]*(v@y)/v.sum()
        diag=(u*u)@inv-v**2/v.sum()
        result.append(np.mean((py/diag[:,None])**2))
    return result
def combine(k,l,m,p):
    take=np.flatnonzero([(m>>i)&1 for i in range(4)])
    a=k[take].mean(0);b=l[take].mean(0)
    if p:return quadratic(a,b)
    return a,b
def selection(k,Y):
    tried=[]
    for mask in range(1,16):
        for poly in [0,1]:
            a,_=combine(k,k,mask,poly)
            for alpha,r in zip(ALPHAS,risk(a,Y)):
                tried.append((r,mask,poly,alpha))
    return {'MRS':min(tried),'narrow':min(r for r in tried if r[3]>=.01),
            'all':min(r for r in tried if r[1]==15)}
def classify(x,y,v):
    """Input shape (cases, channels, steps). Return labels, choices and elapsed seconds."""
    assert x.ndim==v.ndim==3 and x.shape[1:]==v.shape[1:] and x.shape[2]>=10
    Y=labels(y);classes=np.unique(y)
    start=time.perf_counter()
    base=channelgrams(x,v)
    stamp=time.perf_counter()
    pairs=[base,channelgrams(np.diff(x),np.diff(v)),simple(x,v),simple(summary(x),summary(v))]
    k,l=map(np.stack,zip(*[normalized(r) for r in pairs]))
    tx=time.perf_counter()
    choices=selection(k,Y)
    ts=time.perf_counter()
    pred={'B11multi':classes[score(*base,Y).argmax(1)]}
    for name,(_,m,p,a) in choices.items():
        K,L=combine(k,l,m,p)
        pred[name]=classes[score(K,L,Y,a).argmax(1)]
    elapsed=dict(ppv_s=stamp-start,extra_s=tx-stamp,selection_s=ts-tx,solve_s=time.perf_counter()-ts)
    return pred,choices,elapsed
def check():
    x=np.random.default_rng(377).normal(size=(23,7))
    y=labels(np.arange(23)%3)
    x-=x.mean(0)
    k=x@x.T
    np.testing.assert_allclose(risk(k,y),[np.mean(press(k,y,a)**2) for a in ALPHAS],atol=1e-8)
def main():
    check()
    rows=[]
    for d in IDS:
        x,y=load(d,'TRAIN')
        v,t=load(d,'TEST')
        assert set(t)<=set(y)
        seen={u.tobytes() for u in x}
        out=dict(dataset=d,train=len(y),test=len(t),channels=x.shape[1],length=x.shape[2],
                 overlap=sum(z.tobytes() in seen for z in v))
        pred,choices,times=classify(x,y,v)
        for name,a in pred.items():
            out[name]=100*(a==t).mean()
            if name in choices:
                _,m,poly,alpha=choices[name]
                out[name+'_mask']=m;out[name+'_poly']=poly;out[name+'_alpha']=alpha
        rows.append({**out,**times})
        print(d,choices['MRS'][1:],round(out['MRS'],3),round(out['B11multi'],3),flush=True)
        save(rows,'multi')
    df=pd.DataFrame(rows)
    print(df[['MRS','narrow','all','B11multi']].mean())
    for key in ['B11multi','narrow','all']:
        z=df.MRS-df[key]
        print(key,z.mean(),ci(z),(z>0).sum(),(z<0).sum())
    print(df[list(times)].sum())
if __name__=='__main__':main()
