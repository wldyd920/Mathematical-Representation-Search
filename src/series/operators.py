"""Training-centred kernels. No statistics of held-out cases are fitted."""
from dataio import np,pd,time,read,IDS,CACHE,ROOT,OUT,save,hashlib
from multi import risk,ALPHAS,labels,summary,score,quadratic
from local import Local,StandardScaler
from scipy.linalg import eigh
from dataclasses import dataclass
from itertools import product
DEV=list(IDS)
BASE='PDXS'
MORE='FHILC'
@dataclass
class Gram:
    k: np.ndarray
    l: np.ndarray
    diag: np.ndarray
    def scale(self):
        z=max(1.e-12,np.trace(self.k)/len(self.k))
        return Gram(self.k/z,self.l/z,self.diag/z)
    def center(self):
        mu=self.k.mean(0); q=self.l.mean(1)
        return Gram(self.k-mu-mu[:,None]+mu.mean(),self.l-mu-q[:,None]+mu.mean(),
                    self.diag-2*q+mu.mean()).scale()
    def norm(self):
        a=np.sqrt(np.maximum(self.k.diagonal(),1e-12))
        b=np.sqrt(np.maximum(self.diag,1e-12))
        return Gram(self.k/a[:,None]/a,self.l/b[:,None]/a,self.diag/(b*b)).center()
    def multiply(self,other):
        return Gram(self.k*other.k,self.l*other.l,self.diag*other.diag)
    def quad(self):
        return average([self,self.multiply(self)]).center()
    def rbf(self,bw=1.):
        d=self.k.diagonal()
        def evaldist(a,b):
            sq=np.maximum(0.,a[:,None]+d-2*b)
            return np.exp(-sq/(2*bw))
        return Gram(evaldist(d,self.k),evaldist(self.diag,self.l),np.ones(len(self.diag))).center()
    def __add__(self,g):
        return Gram(self.k+g.k,self.l+g.l,self.diag+g.diag)
def average(gs):
    z=sum(gs[1:],gs[0]);w=len(gs)
    return Gram(z.k/w,z.l/w,z.diag/w)
def gram(x,v):
    s=StandardScaler()
    a=s.fit_transform(x.reshape(len(x),-1).astype(float))
    b=s.transform(v.reshape(len(v),-1).astype(float))
    return Gram(a@a.T,b@a.T,(b*b).sum(1))
def ppv(x,v):
    result=None
    for i in range(x.shape[1]):
        op=Local('multi').fit(x[:,i])
        g=gram(op.transform(x[:,i]),op.transform(v[:,i]))
        result=g if result is None else result+g
    return result.scale()
def center_rows(x):
    return x-x.mean(-1,keepdims=True)
def cumulative(x):
    return center_rows(x).cumsum(-1)
def logfft(x):
    return np.log1p(abs(np.fft.rfft(center_rows(x),axis=-1,norm='ortho')[:,:,1:]))
def haar(x):
    parts=[]
    while x.shape[-1]>=2:
        a=x[...,::2][...,:x.shape[-1]//2]; b=x[...,1::2]
        w=a-b
        for s in np.array_split(w,min(4,w.shape[-1]),axis=2):
            parts.extend([s.mean(-1),abs(s).mean(-1),s.std(-1),abs(s).max(-1)])
        x=.5*(a+b)
    return np.hstack(parts)
def lagged(x):
    z=center_rows(x)/np.maximum(x.std(-1,keepdims=True),1e-9)
    return np.hstack([((z[:,:,i:]@z[:,:,:-i].transpose(0,2,1))/(x.shape[-1]-i)).reshape(len(z),-1)
                      for i in (1,2,4,8,16,32) if 2*i<=x.shape[-1]])
def logcov(x):
    z=center_rows(x)
    c=(z@z.transpose(0,2,1))/x.shape[-1]
    lam,q=np.linalg.eigh(c)
    ridge=np.maximum(1e-12,.01*lam.mean(1,keepdims=True))
    mat=(q*np.log(np.maximum(0,lam)+ridge)[:,None,:])@q.transpose(0,2,1)
    i,j=np.triu_indices(x.shape[1])
    return mat[:,i,j]
OPS={'X':lambda x:x,'S':summary,'F':logfft,'H':haar,'I':cumulative,'L':lagged,'C':logcov}
def atoms(x,v):
    assert x.ndim==3 and x.shape[1:]==v.shape[1:] and x.shape[-1]>=10
    assert np.isfinite(x).all() and np.isfinite(v).all()
    result={'P':ppv(x,v),'D':ppv(np.diff(x),np.diff(v))}
    for key,f in OPS.items():result[key]=gram(f(x),f(v)).scale()
    return result
def cache(tag,d,x,v,build=atoms):
    sig=hashlib.sha256(x.tobytes()+v.tobytes()+str(x.shape).encode()).hexdigest()[:16]
    f=CACHE/f'{tag}-{d}-{sig}.npz'
    if f.exists():
        with np.load(f,allow_pickle=False) as a:
            return {k[:-2]:Gram(a[k],a[k[:-1]+'l'],a[k[:-1]+'z']) for k in a if k.endswith('_k')}
    result=build(x,v)
    np.savez(f,**{key+'_'+post:d for key,g in result.items()
                  for post,d in [('k',g.k),('l',g.l),('z',g.diag)]})
    return result
def candidates():
    for i in range(1,16):
        yield ''.join(c for j,c in enumerate(BASE) if i&(1<<j)),'base',i
    for j,s in enumerate(MORE):
        for ix,prefix in enumerate(['',*BASE,'PD',BASE]):yield prefix+s,s,16+7*j+ix
def metric(p,t):
    return 100*(p.argmax(1)==t).mean()
def data(d,tag='dev'):
    x,y=read(d,'TRAIN',tag);v,z=read(d,'TEST',tag)
    assert set(z)<=set(y)
    return x,labels(y),v,np.searchsorted(np.unique(y),z)
def evaluate(A,Y):
    records=[]
    for expr,kind,num in candidates():
        g=average([A[j] for j in expr])
        for q,h in enumerate([g,g.quad()]):
            r,a=min(zip(risk(h.k,Y),ALPHAS))
            records.append((r,num,q,a,expr,kind))
    results={}
    for key in ['base',*MORE,'all']:
        r,num,q,a,expr,kind=min(z for z in records if key=='all' or z[-1] in ('base',key))
        g=average([A[j] for j in expr])
        if q:g=g.quad()
        results[key]=(expr,q,a,r,score(g.k,g.l,Y,a))
    return results
def main():
    ref=pd.read_csv(ROOT/'results/cycle2/multi.csv').set_index('dataset')
    rows=[]
    for d in DEV:
        x,Y,v,t=data(d)
        st=time.perf_counter()
        A=cache('v1',d,x,v)
        mid=time.perf_counter()
        pred=evaluate(A,Y)
        end=time.perf_counter()
        row={'dataset':d,'bank_s':mid-st,'search_s':end-mid}
        for key,(expr,q,a,r,predicted) in pred.items():
            row[key]=metric(predicted,t);row[key+'_expr']=expr
            row[key+'_poly']=q;row[key+'_alpha']=a;row[key+'_risk']=r
        assert abs(row['base']-ref.loc[d,'MRS'])<1e-6,(d,row['base'],ref.loc[d,'MRS'])
        print(d,round(row['base'],2),round(row['all'],2),row['all_expr'],flush=True)
        rows.append(row)
    save(rows,'d')
    print(pd.DataFrame(rows)[['base',*MORE,'all']].mean())
if __name__=='__main__':main()
