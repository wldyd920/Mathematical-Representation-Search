"""Train without a test array. Replay the selected kernel expressions without a search."""
from compose import np,atoms,extra,evaluate,average
from mix import fit_weights

def kernel(s,bank):
    if s in bank:return bank[s]
    for prefix,operation in [('q(', 'quad'),('cos(', 'norm'),('rbf(', 'rbf')]:
        if s.startswith(prefix) and s.endswith(')'):
            return getattr(kernel(s[len(prefix):-1],bank),operation)()
    if s.startswith('(') and s.endswith(')'):
        depth=0
        parts=[]
        start=1
        for i in range(1,len(s)-1):
            if s[i]=='(':depth+=1
            if s[i]==')':depth-=1
            if depth==0 and s[i]=='*':
                return kernel(s[1:i],bank).multiply(kernel(s[i+1:-1],bank)).center()
            if depth==0 and s[i]=='+':
                parts.append(s[start:i]);start=i+1
        if parts:return average([kernel(t,bank) for t in parts+[s[start:-1]]])
    if s and set(s)<=set('PDXSFHILC'):return average([bank[t] for t in s])
    raise ValueError('Unknown expression '+s)

def inputs(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim==2:x=x[:,None,:]
    if x.ndim!=3 or min(x.shape)<1 or x.shape[-1]<10 or not np.isfinite(x).all():
        raise ValueError('Use finite (samples, channels, time) or (samples, time), length >= 10')
    return x

class SeriesSearch:
    def fit(self,x,y):
        x=inputs(x).copy()
        y=np.asarray(y)
        if y.ndim!=1 or len(x)!=len(y) or y.dtype.kind not in 'iufbUS':
            raise ValueError('Provide a vector of numbers or strings, one per observation')
        if y.dtype.kind=='f' and not np.isfinite(y).all():raise ValueError('Missing class')
        classes,target=np.unique(y,return_inverse=True)
        if len(classes)<2:raise ValueError('At least two classes required')
        bank=atoms(x,x[:1]);bank.update(extra(x,x[:1]))
        params={}
        pool=evaluate(bank,np.eye(len(classes))[target],coefficients=params)[3]
        weights=fit_weights(pool,(.1,))['mix0.1'][0]
        ix=np.flatnonzero(weights>0)
        self.x_=x
        self.classes_=classes
        self.weights_=weights[ix]
        self.names_=np.array([pool[i].formula for i in ix])
        self.alpha_=np.array([pool[i].alpha for i in ix])
        self.dual_=np.stack([params[key][0] for key in self.names_])
        self.mu_=np.stack([params[key][1] for key in self.names_])
        return self

    @property
    def formula(self):
        return [dict(formula=str(self.names_[i]),weight=float(self.weights_[i]),alpha=float(self.alpha_[i]))
                for i in np.argsort(-self.weights_)]

    def decision_function(self,x):
        x=inputs(x)
        if x.shape[1:]!=self.x_.shape[1:]:raise ValueError('Channel count or signal length changed')
        bank=atoms(self.x_,x);bank.update(extra(self.x_,x))
        return sum(w*(kernel(name,bank).l@dual+mu) for name,w,dual,mu
                   in zip(self.names_,self.weights_,self.dual_,self.mu_))

    def predict(self,x):
        return self.classes_[self.decision_function(x).argmax(1)]

    def save(self,path):
        np.savez(path,**vars(self))

    @classmethod
    def load(cls,path):
        obj=cls()
        with np.load(path,allow_pickle=False) as f:
            for key in ('x_','classes_','weights_','names_','alpha_','dual_','mu_'):
                setattr(obj,key,f[key])
        return obj
