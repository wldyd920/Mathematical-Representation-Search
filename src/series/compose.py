"""Search over transformations and kernel expressions, using training residuals only."""
from operators import (Gram,gram,average,atoms,cache,data,np,pd,DEV,OUT,save,time,
                       candidates,ALPHAS,BASE,MORE,metric,haar,logcov,lagged,logfft,
                       cumulative,center_rows,summary,eigh,hashlib,CACHE)
from itertools import combinations
from dataclasses import dataclass
from scipy.ndimage import uniform_filter1d

def units(x):
    return center_rows(x)/np.maximum(1.e-8,x.std(-1,keepdims=True))

def trajectory(x):
    """Signed area swept out by channel pairs, plus path endpoints."""
    z=units(x)
    a=z[:,:,:-1]@np.diff(z).transpose(0,2,1)
    i,j=np.triu_indices(x.shape[1],1)
    return np.hstack([z[:,:,0],z[:,:,-1],(a-a.transpose(0,2,1))[:,i,j]/x.shape[-1]])

def intervals(x):
    parts=[]
    for r in [1,2,4,8]:
        for b in np.array_split(x,r,axis=-1):
            parts.extend([b.mean(-1),b.std(-1),b.min(-1),b.max(-1)])
    return np.hstack(parts)

def bands(x):
    z=center_rows(x)
    parts=[]
    for w in [3,9,27]:
        sm=uniform_filter1d(z,size=w,axis=2,mode='nearest')
        parts.append(logcov(z-sm))
        z=sm
    return np.hstack(parts+[logcov(z)])

def angle(x):
    return x/np.maximum(np.sqrt((x*x).sum(1,keepdims=True)),1e-8)

def extra(x,v):
    result={}
    for label,prep,ops in [
        ('diff',lambda a:np.diff(a),[('L',lagged),('C',logcov),('F',logfft),('H',haar)]),
        ('sum',cumulative,[('L',lagged),('C',logcov),('area',trajectory)]),
        ('unit',units,[('X',lambda a:a),('F',logfft),('C',logcov),('blocks',intervals)]),
        ('direction',angle,[('blocks',intervals),('F',logfft)]),
        ('raw',lambda a:a,[('bands',bands),('area',trajectory),('blocks',intervals)])]:
        a,b=prep(x),prep(v)
        for op,f in ops:
            result[f'{op}({label})']=gram(f(a),f(b)).scale()
    return result

@dataclass
class Fit:
    formula: str
    family: str
    alpha: float
    loss: float
    residual: np.ndarray
    scores: np.ndarray

def solve_grid(k,y,alphas):
    """Ridge with unpenalised intercept. One eigensystem handles the grid."""
    lam,u=eigh(k,check_finite=False)
    if lam[0]<-1e-6*max(1.,lam[-1]): raise ValueError('kernel is not PSD')
    inv=1/(lam[:,None]+len(y)*np.array(alphas))
    v=u@(inv*u.sum(0)[:,None])
    den=v.sum(0)
    diag=(u*u)@inv-v*v/den
    offsets=(v.T@y)/den[:,None]
    rotated=u.T@y
    best=None
    for i,a in enumerate(alphas):
        dual=u@(rotated*inv[:,i,None])-v[:,i,None]*offsets[i]
        e=dual/diag[:,i,None]
        cost=np.mean(e**2)
        if best is None or cost<best[0]:best=cost,a,e,dual,offsets[i]
    return best

def evaluate(bank,y,alphas=ALPHAS,temporal=True,audit=None,coefficients=None):
    candidates_seen={}
    pool=[]
    pruned=0
    def consider(name,g,group,grid=alphas):
        nonlocal pruned
        key=(hashlib.sha256(g.k.round(9).tobytes()).digest(),tuple(grid))
        if key in candidates_seen:
            pruned+=1
            return candidates_seen[key]
        loss,a,e,dual,mu=solve_grid(g.k,y,grid)
        entry=Fit(name,group,a,loss,e,g.l@dual+mu)
        if coefficients is not None:coefficients[name]=(dual,mu)
        if audit is not None:audit(entry,g)
        candidates_seen[key]=entry
        pool.append(entry)
        return entry
    def variants(name,g,family):
        linear=consider(name,g,family)
        radial=consider('rbf('+name+')',g.rbf(),family)
        return min(linear.loss,radial.loss)
    # D recipes are explicitly retained with their original grid.
    for expr,kind,_ in (candidates() if temporal else []):
        g=average([bank[j] for j in expr])
        consider(expr,g,'C' if kind=='base' else 'D',ALPHAS)
        consider('q('+expr+')',g.quad(),'C' if kind=='base' else 'D',ALPHAS)
    base=min(pool,key=lambda z:z.loss,default=None)
    baseline=min((z for z in pool if z.family=='C'),key=lambda z:z.loss,default=None)
    primitive=[]
    for name,g in bank.items():
        r=variants(name,g,'atom')
        q=consider('cos('+name+')',g.norm(),'atom')
        if not temporal:consider('q('+name+')',g.quad(),'atom')
        primitive.append((min(r,q.loss),name))
    top=[n for _,n in sorted(primitive)[:5]]
    pairs=[]
    for a,b in combinations(top,2):
        g=average([bank[a],bank[b]])
        name=f'({a}+{b})'
        rank=variants(name,g,'sum')
        pairs.append((rank,a,b))
        consider(f'({a}*{b})',bank[a].multiply(bank[b]).center(),'product')
    for _,a,b in sorted(pairs)[:2]:
        for c in top:
            if c in (a,b):continue
            name='('+'+'.join(sorted([a,b,c]))+')'
            g=average([bank[a],bank[b],bank[c]])
            variants(name,g,'triple')
            consider(f'(({a}+{b})*{c})',average([bank[a],bank[b]]).multiply(bank[c]).center(),'product')
    return baseline,base,min(pool,key=lambda z:z.loss),pool,pruned

def encode(bank_file,pool):
    np.savez(bank_file,names=[p.formula for p in pool],family=[p.family for p in pool],
             loss=[p.loss for p in pool],alpha=[p.alpha for p in pool],
             residual=np.stack([p.residual for p in pool]),pred=np.stack([p.scores for p in pool]))
def decode(path):
    with np.load(path,allow_pickle=False) as z:
        return [Fit(*a) for a in zip(z['names'],z['family'],z['alpha'],z['loss'],z['residual'],z['pred'])]
def main():
    rows=[]
    ref=pd.read_csv(OUT/'d.csv').set_index('dataset')
    for d in DEV:
        x,Y,v,t=data(d)
        b=cache('v1',d,x,v)
        st=time.perf_counter()
        b.update(cache('ops',d,x,v,extra))
        mid=time.perf_counter()
        C,D,E,pool,n=evaluate(b,Y)
        elapsed=time.perf_counter()-mid
        encode(CACHE/(d+'_e.npz'),pool)
        assert abs(metric(D.scores,t)-ref.loc[d,'all'])<1.e-6
        rows.append(dict(dataset=d,bank=len(b),forms=len(pool),duplicates=n,extra_s=mid-st,search_s=elapsed,
                         C=metric(C.scores,t),D=metric(D.scores,t),E=metric(E.scores,t),
                         expr=E.formula,alpha=E.alpha,loss=E.loss))
        print(d,E.formula,round(rows[-1]['E'],3),flush=True)
    save(rows,'e')
    print(pd.DataFrame(rows)[['C','D','E','forms','duplicates']].mean())
if __name__=='__main__':main()
