"""All 12 singletons, 66 pairs and 220 triples on two TRAIN-only splits."""
from tasks import (np, pd, CACHE, RES, HERE, DEVELOPMENT, POOLS, save, time, NAMES, internal,
                   digest, sys)
from library import build, sketch
from operators import average, Gram
from scipy.linalg import solve, cho_factor, cho_solve
from itertools import combinations
import os

DIR = CACHE/'teach-v2'
DIR.mkdir(exist_ok=True)
SINGLE = list(combinations(range(len(NAMES)),1))
PAIRS = list(combinations(range(len(NAMES)),2))
TRIPLES = list(combinations(range(len(NAMES)),3))
GROUPS = SINGLE + PAIRS + TRIPLES
OPTIONS = np.array([[j for j in range(len(NAMES)) if j not in p] for p in PAIRS])
EX = np.array([[GROUPS.index(tuple(sorted(p+(int(j),)))) for j in row]
               for p,row in zip(PAIRS,OPTIONS)])
SEEDS = (1201,1202)
ALPHA = .01


def path(d, s):
    return DIR/f'{d}_{s}.npz'


def representative(g):
    # Numerically near-constant channels can leave centering error after
    # StandardScaler. Project it out in Gram space without rescaling tiny noise.
    z = average([g,g.rbf()])
    u,v = z.k.mean(0),z.l.mean(1)
    return Gram(z.k-u-u[:,None]+u.mean(),z.l-u-v[:,None]+u.mean(),
                z.diag-2*v+u.mean())


def ridge(K,L,Y,alpha=ALPHA,press=False):
    """LOO error with a fixed design and an unpenalized intercept."""
    n = len(K)
    a = K.copy()
    a.flat[::n+1] += n*alpha
    fac = cho_factor(a, check_finite=False)
    dual = cho_solve(fac,Y-Y.mean(0),check_finite=False)
    score = L @ dual + Y.mean(0)
    if not press:
        return score,None
    inv = cho_solve(fac,np.eye(n),check_finite=False)
    diag = inv.diagonal()-1/(n*n*alpha)
    assert np.all(diag>1e-10)
    return score,dual/diag[:,None]


def validate():
    rng = np.random.default_rng(708)
    x = rng.normal(size=(18,7))
    x -= x.mean(0)
    k = x @ x.T
    y = np.eye(3)[rng.integers(3,size=len(x))]
    _,e = ridge(k,k[:1],y,press=True)
    for i in range(len(x)):
        ix = np.arange(len(x))!=i
        z = x[ix]-x[ix].mean(0)
        coef = solve(z.T@z+np.eye(7)*len(x)*ALPHA,z.T@(y[ix]-y[ix].mean(0)),assume_a='pos')
        p = (x[i]-x[ix].mean(0))@coef+y[ix].mean(0)
        np.testing.assert_allclose(y[i]-p,e[i],atol=1e-8)
    assert len(GROUPS)==298 and (np.unique(EX,return_counts=True)[1]==3).all()


def run(d,seed):
    x,Y,v,truth,meta = internal(d,seed)
    tic = time.perf_counter()
    times,bank = [],[]
    for name in NAMES:
        t = time.perf_counter()
        bank.append(representative(build(name,x,v)))
        times.append(time.perf_counter()-t)
    info = sketch(x,Y)
    K = np.stack([a.k for a in bank])
    assert np.max(np.abs(K.mean(-1))) < 1.e-6
    ytrue = np.eye(Y.shape[1])[truth]
    press,err,correct,prediction = [],[],[],[]
    for g in GROUPS:
        Z = average([bank[i] for i in g])
        s,e = ridge(Z.k,Z.l,Y,press=len(g)<3)
        if e is not None:
            press.append(e)
        assert np.isfinite(s).all()
        p = s.argmax(1)
        err.append(((s-ytrue)**2).sum(1).mean())
        prediction.append(p)
        correct.append((p==truth).sum())
    extra = dict(seconds=time.perf_counter()-tic,
                 yhash=digest(truth),xhash=digest(x),ytrain=digest(Y))
    tmp = path(d,seed).with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**meta,**extra,correct=np.array(correct),sse=np.array(err),
                 cost=np.array(times),risk=np.array(press),K=K.astype('float32'),
                 predictions=np.array(prediction,dtype=np.int16),truth=truth,info=info)
    tmp.replace(path(d,seed))


def summarize():
    tasks, rows,costs = [],[],[]
    for d in DEVELOPMENT:
        for seed in SEEDS:
            with np.load(path(d,seed),allow_pickle=False) as z:
                keys = 'dataset group seed rows fit validation classes channels length fit_hash validation_hash seconds yhash xhash ytrain'.split()
                meta = {k:z[k].item() for k in keys}
                # Origin changes affect only grouped analyses, never the numerical task split.
                from tasks import origin
                meta['group']=origin(d)
                tasks.append(meta)
                y,p=z['truth'],z['predictions']
                ok = (y==p).sum(1)
                assert np.array_equal(ok,z['correct']) and len(y)==meta['validation']
                assert digest(y)==meta['yhash']
                mse = (z['risk']**2).sum(-1).mean(-1)
                sse = z['sse']
                for j,g in enumerate(GROUPS):
                    rows.append((d,seed,j,ok[j],len(y),sse[j],mse[j] if j<len(mse) else np.nan))
                costs.extend((d,seed,k,t) for k,t in zip(NAMES,z['cost']))
    save(tasks,'12/splits')
    save([dict(key=i,formula='+'.join(NAMES[j] for j in g),size=len(g)) for i,g in enumerate(GROUPS)],'12/formulas')
    save(pd.DataFrame(rows,columns=['dataset','seed','key','correct','n','squared_error','press']),'12/outcomes')
    save(pd.DataFrame(costs,columns=['dataset','seed','op','seconds']),'12/build_times')
    print('checked',len(rows),'outcomes,',len(tasks)*EX.size,'deltas')
    assert len(rows)==89400


if __name__=='__main__':
    validate()
    for i,d in enumerate(DEVELOPMENT):
        if any(d in POOLS[pool] and not (RES/(pool+'_files.csv')).exists() for pool in ('extra','reserve')):
            print('waiting for extra files, resume later')
            break
        start = time.perf_counter()
        for seed in SEEDS:
            if not path(d,seed).exists():
                run(d,seed)
        print(i+1,d,round(time.perf_counter()-start,2),flush=True)
    else:
        summarize()
