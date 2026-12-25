"""Compare within-dataset train profiles to independent splits without score prediction."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="2"
from data import np, pd, folds, save, KINDS, ROLES
from representation import transform, summary, structure, signal, accuracy, features
from sklearn.model_selection import StratifiedKFold
from time import perf_counter
from scipy.stats import spearmanr


def rank(a,b):
    return float(spearmanr(a,b).statistic) if np.ptp(a)>1e-14 and np.ptp(b)>1e-14 else 0.


def internal(f,kind):
    scores = []
    cv = StratifiedKFold(3,shuffle=True,random_state=f.seed)
    for i,j in cv.split(f.source,f.y):
        a,b = f.inputs(i,j)
        scores.append([accuracy(u,f.y[i],v,f.y[j]) for _,u,v in transform(kind,a,b)])
    return np.mean(scores,axis=0)


def measure(f):
    kind = KINDS[f.name]
    rng = np.random.default_rng(f.seed+9421)
    x,held = f.inputs()
    y,t = f.y,f.labels
    # Choices freeze before the held-out labels are used.
    st = perf_counter()
    vec = features(kind,x,y)
    profile_ms = (perf_counter()-st)*1000.
    st = perf_counter()
    cv = internal(f,kind)
    cv_ms = (perf_counter()-st)*1000.
    shuffled = rng.permutation(y)
    names,train,control = [],[],[]
    for name,z,_ in transform(kind,x,x[:1]):
        names.append(name)
        train.append(signal(z,y))
        control.append(signal(z,shuffled)[0])
    q,naive = np.array(train).T
    assert np.allclose(q,vec[-6:])
    choices = dict(raw=0, corrected=q.argmax(),unadjusted=naive.argmax(),
                   permuted=np.argmax(control),internal_cv=cv.argmax())
    # No gradients or tuning use this block.
    outcomes = []
    for _,u,v in transform(kind,x,held):
        outcomes.append([*signal(v,t),accuracy(u,y,v,t)])
    ref,uncorrected,ba = np.array(outcomes).T
    info = dict(dataset=f.name,seed=f.seed,kind=kind)
    ops = [dict(**info,operator=name,q_train=q[i],q_test=ref[i],ba=ba[i],
                naive_train=naive[i],naive_test=uncorrected[i],cv=cv[i],
                shuffle_train=control[i]) for i,name in enumerate(names)]
    selected = [dict(**info,rule=k,choice=names[i],test_signal=ref[i],
                     q_regret=max(ref)-ref[i],test_ba=ba[i],ba_regret=max(ba)-ba[i],
                     gain=ba[i]-ba[0]) for k,i in choices.items()]
    selected.append(dict(**info,rule="uniform_expectation",choice="all",
                         test_signal=ref.mean(),q_regret=max(ref)-ref.mean(),
                         test_ba=ba.mean(),ba_regret=max(ba)-ba.mean(),gain=ba.mean()-ba[0]))
    metrics = dict(**info,train=len(y),test=len(t),classes=len(np.unique(y)),min_class=np.bincount(y).min(),
                   raw_width=f.source.shape[1],width=x.shape[1],
                   nominal=len(ROLES.get(f.name,[])),
                   missing=float(f.source.isna().to_numpy().mean()) if kind=="table" else 0.,
                   rho=rank(q,ref),naive_rho=rank(naive,uncorrected),shuffle_rho=rank(control,ref),
                   rho_ba=rank(q,ba),cv_rho_ba=rank(cv,ba),
                   same_best=float(ref.max()-ref[q.argmax()]<1e-10),
                   profile_ms=profile_ms,cv_ms=cv_ms,**{f"v{i:02}":v for i,v in enumerate(vec)})
    return ops,selected,metrics


def invariance(f):
    name,kind = f.name,KINDS[f.name]
    x,_ = f.inputs()
    y = f.y
    base = features(kind,x,y)
    a = []
    def compare(case,z,t):
        vector = features(kind,z,t)
        delta = abs(vector-base)
        a.append(dict(dataset=name,seed=f.seed,kind=kind,case=case,
                      marginal_max=delta[:10].max(),structure_max=delta[10:13].max(),
                      effects_max=delta[13:].max(),changed_winner=int(np.argmax(base[13:])!=np.argmax(vector[13:])),
                      ordered_before=base[10],ordered_after=vector[10]))
    rng = np.random.default_rng(904+f.seed)
    ix = rng.permutation(len(x))
    compare("rows",x[ix],y[ix])
    compare("labels_renamed",x,y.max()-y)
    compare("labels_shuffled",x,rng.permutation(y))
    compare("positions",x[:,rng.permutation(x.shape[1])],y)
    if kind=="image":
        width = int(np.sqrt(x.shape[1]))
        compare("transpose",x.reshape(-1,width,width).transpose(0,2,1).reshape(x.shape),y)
    if name in ROLES:
        for k in (91,101,111):
            z,_ = f.inputs(recode=k)
            compare("categories_"+str(k),z,y)
    return a


def schema_test(f):
    if f.name not in ROLES: return []
    result = []
    for aware in (True,False):
        for k in range(10):
            x,b = f.inputs(roles=aware,recode=100+k)
            y,t = f.y,f.labels
            result.append(dict(dataset=f.name,seed=f.seed,role_aware=int(aware),
                               mapping=k,score=accuracy(x,y,b,t)))
    return result


if __name__=="__main__":
    ops,sel,summ,inv,tags = [],[],[],[],[]
    for f in folds():
        o,s,m = measure(f)
        ops.extend(o)
        sel.extend(s)
        summ.append(m)
        inv.extend(invariance(f))
        tags.extend(schema_test(f))
        print(f.name,f.seed,flush=True)
    save("effects",ops)
    save("choices",sel)
    save("profiles",summ)
    save("invariance",inv)
    save("roles",tags)
