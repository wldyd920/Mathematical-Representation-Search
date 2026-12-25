"""Data integrity, exact LOO, role tests, and small-sample sensitivity."""
from followup import folds,follow_folds,leave_one,OUT,np,pd,save
from sources import CACHE,sha256
from data import table_fit
from representation import predict_centroid,signal,transform
from sklearn.metrics import balanced_accuracy_score
from itertools import product,chain
from scipy.spatial.distance import pdist


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def verify_files():
    df = pd.concat([read("sources"),read("extra_sources")])
    assert len(df)==df.file.nunique()==59
    for row in df.itertuples():
        fn = CACHE / row.file
        assert row.bytes==fn.stat().st_size and row.sha256==sha256(fn.read_bytes()).hexdigest()


def verify_code():
    rng = np.random.default_rng(937)
    for trial in range(10):
        y = np.repeat([0,2,4,6],[4,5,6,7])
        x = rng.normal(size=(len(y),7))
        a = []
        for i,z in enumerate(x):
            ix = np.arange(len(y))!=i
            a.append(predict_centroid(x[ix],y[ix],z[None,:])[0])
        assert np.isclose(leave_one(x,y),balanced_accuracy_score(y,a))
        g = [x[y==c] for c in np.unique(y)]
        w = [v.var(0,ddof=1).sum() for v in g]
        d = pdist(np.stack([v.mean(0) for v in g]),"sqeuclidean").mean()
        adj = d - 2*np.mean([u/len(v) for u,v in zip(w,g)])
        assert np.isclose(signal(x,y)[0],adj/(adj+2*np.mean(w)))
    a = pd.DataFrame({0:["a","b","b"],1:[0.,2.,np.nan]})
    b = pd.DataFrame({0:["b"],1:[5.]})
    c = pd.DataFrame({0:["c"],1:[1e9]})
    u,v = table_fit("credit",a,b)
    z,t = table_fit("credit",a,c)
    assert z[-1,-1]==1 and not t[0,:-1].any()
    for (_,m,_),(_,n,_) in zip(transform("table",u,v),transform("table",z,t)):
        np.testing.assert_allclose(m,n)


def overlaps():
    def rows(x):
        if isinstance(x,pd.DataFrame):
            return [tuple(r) for r in x.fillna("__NA__").to_numpy(dtype=object)]
        return [r.tobytes() for r in np.asarray(x,dtype=np.float64)+0.]
    results = []
    for f in chain(folds(),follow_folds()):
        train = set(rows(f.source))
        dup = sum(k in train for k in rows(f.target))
        results.append(dict(dataset=f.name,seed=f.seed,train=len(f.y),test=len(f.labels),
                            train_unique=len(train),test_matched=dup))
    save("overlap",results)


def verify_outputs():
    f = read("followup")
    assert len(f)==53 and f.dataset.nunique()==35
    assert not set(f.dataset[f["sample"]=="extra"]) & set(f.dataset[f["sample"]=="initial"])
    ops = read("diagnostics")
    assert len(ops)==318 and not ops.isna().any().any()
    for r in f.itertuples():
        frame = ops[(ops.dataset==r.dataset)&(ops.seed==r.seed)]
        assert len(frame)==6
        for name,score in (("corrected","q"),("leave_one","loo"),("internal_cv","cv")):
            chosen = frame.loc[frame[score].idxmax()]
            assert chosen.operator==getattr(r,name+"_op")
            assert np.isclose(chosen.ba,getattr(r,name))
        assert np.isclose(frame.ba.max(),r.oracle)
    inv = read("invariance")
    keep = inv.case.str.startswith(("rows","labels_renamed","categories")) | (
        (inv.kind=="table")&(inv.case=="positions"))
    assert inv[keep][["marginal_max","structure_max","effects_max"]].max().max()<1e-8
    assert inv.marginal_max.max()<1e-8
    assert len(read("controls"))==2880 and len(read("choices"))==270
    roles = read("stock_fields")
    assert roles.allow.sum()==8 and all(roles[roles.allow==1].role=="this_week_close")
    rows = read("stock_audit").iloc[0]
    assert rows.train==330 and rows.last_target<rows.test_start and rows.purged==30


def sensitivity():
    z = read("datasets").query("sample=='extra'")
    results = []
    for ref in ("corrected","internal_cv","raw"):
        diff = 100*(z.leave_one-z[ref]).to_numpy()
        signs = np.array(list(product([-1,1],repeat=len(z))))
        p = np.mean(abs(signs@diff)>=abs(diff.sum())-1e-10)
        sub = (diff.sum()-diff)/(len(z)-1)
        results.append(dict(reference=ref,difference=diff.mean(),omit_one_low=sub.min(),
                            omit_one_high=sub.max(),p_sign_flip=p))
    save("sensitivity",results)
    d = read("datasets").query("sample=='initial'")
    bad = read("overlap").query("test_matched>0").dataset.unique()
    good = d[~d.dataset.isin(bad)]
    cols = ["raw","corrected","leave_one","internal_cv","rho_q","rho_loo","rho_cv"]
    original = read("profiles").groupby("dataset").rho.mean()
    save("robustness",[dict(scope=k,n=len(v),rho=original.loc[v.dataset].mean(),
                            **v[cols].mean().to_dict()) for k,v in
                       [("full",d),("no_overlap",good),
                        ("no_overlap_one_sony",good[good.dataset!="SonyAIBORobotSurface2"])]])


if __name__=="__main__":
    verify_files()
    verify_code()
    verify_outputs()
    overlaps()
    sensitivity()
    print("All checks passed")
