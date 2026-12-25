"""Pair methods within dataset, weight datasets equally, keep cohorts apart."""
from data import np,pd,save,OUT

KEYS = ["sample","kind","dataset"]
SCORES = ["raw","corrected","leave_one","internal_cv","oracle"]
AUX = ["rho_q","rho_loo","rho_cv"]


def paired(delta):
    rng = np.random.default_rng(20261226)
    means = rng.choice(delta,(10000,len(delta)),replace=True).mean(1)
    lo,hi = np.percentile(means,[2.5,97.5])
    return dict(pp=delta.mean(),lo=lo,hi=hi,
                win=(delta>1e-8).sum(),tie=(abs(delta)<=1e-8).sum(),loss=(delta< -1e-8).sum())


def main():
    f = pd.read_csv(OUT/"followup.csv")
    ds = f.groupby(KEYS,as_index=False)[SCORES+AUX].mean()
    ops = pd.read_csv(OUT/"diagnostics.csv")
    spectra = ops[ops.kind=="sequence"].pivot(index=KEYS,columns="operator",values="ba")
    spectra = spectra[["spectrum","diff_spectrum"]].reset_index()
    spectra["pp"] = (spectra.diff_spectrum-spectra.spectrum)*100
    save("spectra",spectra)
    save("datasets",ds)
    groups,compare = [],[]
    for group,z in ds.groupby("sample"):
        for family,v in [("all",z),*list(z.groupby("kind"))]:
            if group=="extra" and family!="all":
                continue
            info = dict(sample=group,kind=family,count=len(v))
            groups.append(dict(**info,**v[SCORES+AUX].mean().to_dict()))
            for a,b in [("corrected","raw"),("leave_one","corrected"),
                        ("leave_one","raw"),("leave_one","internal_cv"),
                        ("internal_cv","corrected"),("internal_cv","raw")]:
                delta = 100*(v[a]-v[b]).to_numpy()
                compare.append(dict(**info,method=a,reference=b,**paired(delta)))
    save("macro",groups)
    save("comparison",compare)


if __name__=="__main__":
    main()
