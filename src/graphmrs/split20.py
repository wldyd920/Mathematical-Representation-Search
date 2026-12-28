"""Pre-registered MRS development split. Reads only TRAIN through the frozen stage 12 loader."""
from shared import WORK, digest, save, np, legacy, seedof, table
from collections import defaultdict


def build():
    api = legacy()
    groups = defaultdict(list)
    for d in api.DEVELOPMENT:
        groups[api.origin(d)].append(d)
    assert len(groups) == 88
    parents = {g:g for g in groups}
    def root(g):
        while g != parents[g]:
            g = parents[g]
        return g
    seen, duplicate, rows = {}, [], []
    path = WORK/"dev"
    path.mkdir(exist_ok=True)
    for i, d in enumerate(sorted(api.DEVELOPMENT)):
        name = path/(d+".npz")
        g = api.origin(d)
        if not name.exists():
            x, labels = api.dev(d)
            _, y = np.unique(labels.astype(str), return_inverse=True)
            np.savez_compressed(name, x=x.astype("f4"), y=y)
        with np.load(name, allow_pickle=False) as z:
            x, y = z["x"], z["y"]
        hashes = api.cases(x)
        for key in set(hashes):
            prev = seen.setdefault(key, (g,d))
            if root(prev[0]) != root(g):
                a,b = sorted([root(prev[0]),root(g)])
                parents[b] = a
                duplicate.append(dict(task=d,overlap=prev[1],joined=a))
        rows.append(dict(dataset=d,origin=g,rows=len(y),classes=len(set(y)),channels=x.shape[1],
                         steps=x.shape[2],unique=len(set(hashes)),fingerprint=digest(
                         (",".join(hashes)+"|"+",".join(map(str,y))).encode())))
        if i%15 == 0:
            print(i,d,len(y),flush=True)
    gs = sorted(set(map(root,groups)), key=lambda g:digest("MRS20/"+g))
    assign = {s:("prior" if i<50 else "feedback" if i<68 else "transfer") for i,s in enumerate(gs)}
    for r in rows:
        g = root(r["origin"])
        r.update(source=g, split=assign[g])
    for g in gs:
        family = [r for r in rows if r["source"]==g]
        # One representative without inspecting scores. Require at least a validation class.
        rep = min(family, key=lambda r:(r['unique'] < 2*r['classes'],seedof("rep20/"+r["dataset"])))
        for r in family:
            r["representative"] = int(r is rep)
    print("merges",duplicate)
    df = save("20/sources",rows)
    print(df.groupby("split").agg({"dataset":"size","representative":"sum","rows":"sum"}))
    assert df.groupby("source").split.nunique().max()==1
    assert df.representative.sum()==len(gs)


if __name__=="__main__":
    build()
