"""Signal classifier with train-only structural decisions and pickle-free persistence."""
from structure import select,rules,quadratic,score
from bank import np,features,labels,kernel,W,POOLS,solve

def choose(x,y):
    # Balanced search sample. No official test data and no test labels.
    if len(y)>128:
        rng=np.random.default_rng(418)
        bins=[list(rng.permutation(np.flatnonzero(y==c))) for c in np.unique(y)]
        ix=[]
        while len(ix)<128:
            for bucket in bins:
                if bucket and len(ix)<128:ix.append(bucket.pop())
        x,y=x[ix],y[ix]
    a,_=features(x)
    k=np.stack([kernel(b,b[:1])[0] for b in a])
    Y=labels(y)
    mask,n=select(k,Y)
    K=np.tensordot(W[mask-1],k,1)
    _,poly,alpha=rules(K,Y)
    return int(mask),int(poly),float(alpha),n

def describe(mask,poly,alpha):
    names=[('diff' if j>=5 else 'raw')+'_'+POOLS[j%5] for j in range(10) if mask>>j&1]
    return dict(branches=names,interaction=bool(poly),ridge_per_sample=alpha)

def design(fit,mask):
    parts=[]
    for j,a in enumerate(fit):
        if mask>>j&1:
            _,_,mu,inv=kernel(a,a[:1])
            parts.append((j,mu,inv*np.sqrt(W[mask-1,j])))
    return parts
def transform(feats,parts):
    return np.hstack([(feats[j]-mu)*inv for j,mu,inv in parts])

class SignalSearch:
    def fit(self,x,y):
        x=np.asarray(x,dtype=float)
        y=np.asarray(y)
        if x.ndim!=2 or x.shape[1]<10 or not np.isfinite(x).all():raise ValueError('finite signals of length >=10 required')
        if y.dtype.kind=='O':y=y.astype(str)
        if y.shape!=(len(x),) or not 2<=len(np.unique(y))<=128:raise ValueError('2 to 128 classes required')
        self.classes=np.unique(y)
        self.length=x.shape[1]
        self.mask,self.poly,self.alpha,self.proposals=choose(x,y)
        feat,self.cuts=features(x)
        self.parts=design(feat,self.mask)
        self.train=transform(feat,self.parts)
        K=self.train@self.train.T
        self.center=np.zeros(len(x));self.scale=1.
        if self.poly:
            gram=.5*(K+K*K)
            self.center=gram.mean(0)
            K=gram-self.center-self.center[:,None]+self.center.mean()
            self.scale=max(1.e-12,np.trace(K)/len(K))
            K/=self.scale
        Y=labels(y)
        self.offset=Y.mean(0)
        self.dual=solve(K+self.alpha*len(x)*np.eye(len(x)),Y-self.offset,assume_a='pos')
        return self
    @property
    def formula(self):
        return describe(self.mask,self.poly,self.alpha)
    def decision_function(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.length or not np.isfinite(x).all():raise ValueError('length or values invalid')
        rows=[]
        for i in range(0,len(x),128):
            blocks,_=features(x[i:i+128],self.cuts)
            Z=transform(blocks,self.parts)
            L=Z@self.train.T
            if self.poly:
                L=.5*(L+L*L)
                L=(L-L.mean(1,keepdims=True)-self.center+self.center.mean())/self.scale
            rows.append(L@self.dual+self.offset)
        return np.vstack(rows)
    def predict(self,x):return self.classes[self.decision_function(x).argmax(1)]
    def save(self,path):
        data={k:v for k,v in vars(self).items() if k not in ('parts','cuts')}
        for j,mu,inv in self.parts:data['b'+str(j)]=np.stack([mu,inv])
        for (j,d),v in self.cuts.items():data[f'c{j}_{d}']=v
        np.savez(path,**data)
    @classmethod
    def load(cls,path):
        obj=cls()
        obj.parts=[];obj.cuts={}
        with np.load(path,allow_pickle=False) as f:
            for key in f.files:
                if key.startswith('b') and key[1:].isdigit():obj.parts.append((int(key[1:]),*f[key]))
                elif key.startswith('c') and '_' in key:obj.cuts[tuple(map(int,key[1:].split('_')))]=f[key]
                else:setattr(obj,key,f[key].item() if f[key].ndim==0 else f[key])
        return obj
if __name__=='__main__':
    from bank import manifests,fetch,split,unique
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from search import dot
    import pandas as pd
    from bank import OUT
    result=pd.read_csv(OUT/'structure.csv').set_index('dataset')
    for name in ['ArrowHead','Beef','CBF','Coffee','ItalyPowerDemand','BME','GunPoint','UMD']:
        row=next(r for r in manifests().itertuples() if r.file==name+'_TRAIN.ts')
        x,y=unique(*fetch(row));i,j=split(y)
        m=SignalSearch().fit(x[i],y[i])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz'
            m.save(path)
            q=SignalSearch.load(path)
        p=m.decision_function(x[j])
        diff=abs(p-q.decision_function(x[j])).max()
        assert diff<=1e-7 and m.formula==q.formula
        a,c=features(x[i]);b,_=features(x[j],c)
        ks,ls=map(np.stack,zip(*[kernel(a1,b1)[:2] for a1,b1 in zip(a,b)]))
        K,L=dot(W[m.mask-1],ks),dot(W[m.mask-1],ls)
        if m.poly:K,L=quadratic(K,L)
        np.testing.assert_allclose(p,score(K,L,labels(y[i]),m.alpha),atol=1e-7)
        assert abs(result.loc[name,'tuned']-100*np.mean(m.classes[p.argmax(1)]==y[j]))<1e-6
        print(name,m.mask,m.poly,m.alpha,diff)
