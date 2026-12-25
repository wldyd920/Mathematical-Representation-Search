"""Fixed representation, leave-one-out diagnostic. Separate the two cohorts."""
from study import internal, rank
from data import np, pd, folds, KINDS, OUT, Fold, series, save
from extra import EXTRA
from representation import transform, signal, accuracy, features
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score
from time import perf_counter


def leave_one(x,y):
    labels,ix,n = np.unique(y,return_inverse=True,return_counts=True)
    assert min(n)>1
    means = np.stack([x[y==c].mean(0) for c in labels])
    d = cdist(x,means,"sqeuclidean")
    d[np.arange(len(x)),ix] *= (n[ix]/(n[ix]-1))**2
    return balanced_accuracy_score(y, labels[d.argmin(1)])


def follow_folds():
    for name in EXTRA:
        x,y = series(name,"TRAIN")
        v,t = series(name,"TEST")
        keys,labels = np.unique(y,return_inverse=True)
        assert set(t)==set(keys) and np.bincount(labels).min()>=3
        assert np.isfinite(x).all() and np.isfinite(v).all()
        KINDS[name] = "sequence"
        yield Fold(name,17,x,labels,v,np.searchsorted(keys,t))


def evaluate(f,old):
    kind = KINDS[f.name]
    x,held = f.inputs()
    sample = "initial" if old is not None else "extra"
    tag = dict(sample=sample,dataset=f.name,kind=kind,seed=f.seed)
    start = perf_counter()
    ops,loo = [],[]
    for name,a,_ in transform(kind,x,x[:1]):
        ops.append(name)
        loo.append(leave_one(a,f.y))
    ms = 1000*(perf_counter()-start)
    vec = features(kind,x,f.y)
    q = vec[-6:]
    if old is None:
        cv = internal(f,kind)
    else:
        s = old[(old.dataset==f.name)&(old.seed==f.seed)].set_index("operator").loc[ops]
        assert np.allclose(s.q_train,q)
        cv = s.cv.to_numpy()
    frozen = dict(raw=0,corrected=q.argmax(),leave_one=np.argmax(loo),internal_cv=cv.argmax())
    if old is None:
        ba = np.array([accuracy(a,f.y,b,f.labels) for _,a,b in transform(kind,x,held)])
    else:
        ba = s.ba.to_numpy()
    rows = [dict(**tag,operator=name,q=q[i],loo=loo[i],cv=cv[i],ba=ba[i])
            for i,name in enumerate(ops)]
    profile = dict(**tag,train=len(x),test=len(held),classes=len(np.unique(f.y)),width=x.shape[1],
                   rho_q=rank(q,ba),rho_loo=rank(loo,ba),rho_cv=rank(cv,ba),loo_ms=ms,
                   **{f"v{i:02}":v for i,v in enumerate(vec)})
    for rule,i in frozen.items():
        profile[rule+"_op"] = ops[i]
        profile[rule] = ba[i]
    profile["oracle"] = ba.max()
    return rows,profile


if __name__=="__main__":
    old = pd.read_csv(OUT/"effects.csv")
    ops,profiles = [],[]
    for cohort,reference in ((follow_folds(),None),(folds(),old)):
        for f in cohort:
            rows,row = evaluate(f,reference)
            ops.extend(rows)
            profiles.append(row)
    save("diagnostics",ops)
    save("followup",profiles)
    print(len(profiles),"splits evaluated")
