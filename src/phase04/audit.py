"""Semantic checks, anti-leakage stress tests and evidence coverage. No prediction."""
from collections import Counter,defaultdict
from decimal import Decimal
from random import Random
from papers import read,save
from build import benefit


def verify_pair(r,a,b):
    if r["grade"]!="direct" or r["allowed"]!="paired_candidate":
        raise ValueError("only direct candidates")
    if a["paper"]!=b["paper"] or a["version"]!=b["version"] or a["table"]!=b["table"]:
        raise ValueError("incompatible source")
    if (a["paper"],a["table"])!=(r["paper"],r["table"]):
        raise ValueError("wrong reference")
    if a["reported"]=="-" or b["reported"]=="-":
        raise ValueError("missing score")
    k = r["paper"]
    if k=="norm":
        tags = {"5":("PatchTST","test1"),"6":("PatchTST","test2"),
                "9":("DLinear","test1"),"10":("DLinear","test2")}
        model,split = tags[r["table"]]
        expected = r["dataset"]+" "+r["lookback"]+"-"+r["horizon"]
        match = (a["row"]==b["row"]==expected and (a["column"],b["column"])==
                 ("w/o affine Standard BP","w/o affine Normalized BP") and
                 (r["model"],r["split"],r["metric"],r["direction"])==(model,split,"MSE","down") and
                 (r["before"],r["after"])==("mse","window_mse") and r["budget"]=="1200 epochs" and
                 r["dataset"] in ("Solar","Traffic","Electricity") and r["repeats"]==
                 ("1" if r["dataset"]=="Traffic" and int(r["horizon"])>=168 else "5") and
                 r["batch"]==("64" if int(r["horizon"])>=168 else "256"))
    elif k=="glu":
        ids = {"ReLU":"ff_relu","GELU":"ff_gelu","Swish":"ff_silu",
               "ReGLU":"gl_relu","GEGLU":"gl_gelu","SwiGLU":"gl_silu"}
        match = (a["column"]==b["column"]==r["budget"].split()[0] and
                 a["column"] in ("65536","524288") and
                 (a["row"],b["row"]) in {("ReLU","GELU"),("ReLU","Swish"),
                                           ("ReGLU","GEGLU"),("ReGLU","SwiGLU")} and
                 r["model"]=="T5-like d_ff="+("3072" if a["row"]=="ReLU" else "2048") and
                 (r["dataset"],r["split"],r["metric"],r["direction"])==
                 ("C4","heldout","log_perplexity","down") and
                 (r["before"],r["after"])==(ids[a["row"]],ids[b["row"]]))
    elif k=="mish" and r["table"]=="1":
        match = (a["column"]==b["column"]=="mean accuracy" and a["row"]=="ReLU" and
                 r["model"]=="SqueezeNet" and r["repeats"]=="23" and r["budget"]=="50 epochs" and
                 (r["dataset"],r["split"],r["metric"],r["direction"])==
                 ("CIFAR10","test","accuracy_pct","up") and
                 (r["before"],r["after"])==("relu",b["row"].lower()))
    elif k=="mish" and r["table"]=="2":
        match = (a["row"]==b["row"]==r["model"] and (a["column"],b["column"])==("ReLU","Mish")
                 and (r["dataset"],r["split"],r["metric"],r["direction"])==
                 ("CIFAR10","test","accuracy_pct","up") and (r["before"],r["after"])==("relu","mish"))
    elif k=="sat":
        match = (a["column"]==b["column"]==r["model"] and
                 r["model"] in {"MobileNet","MobileNet V2","VGG-11","VGG-13"} and
                 a["row"] in ("GELU","Mish","SiLU") and b["row"]=="S"+a["row"] and
                 (r["dataset"],r["split"],r["metric"],r["direction"])==
                 ("CIFAR100","test","top1_accuracy_pct","up") and
                 (r["before"],r["after"])==(a["row"].lower(),b["row"].lower()))
    else:
        match = False
    if not match or not r["budget"]:
        raise ValueError("formula, location or context mismatch")
    if (a["reported"],b["reported"])!=(r["baseline"],r["changed"]):
        raise ValueError("score mismatch")
    if benefit(a["reported"],b["reported"],r["direction"])!=r["benefit"]:
        raise ValueError("delta mismatch")


def components(rows,axes):
    """Transitive closure. A shared value on any protected axis joins two rows."""
    sets = [{j} for j in range(len(rows))]
    for axis in axes:
        by = defaultdict(set)
        for j,r in enumerate(rows):
            by[r[axis]].add(j)
        for group in by.values():
            merged = set().union(*(sets[j] for j in group))
            for j in merged:
                sets[j] = merged
    return sorted({tuple(sorted(x)) for x in sets},key=lambda x:-len(x))


def diagnose(groups):
    rows,folds = [],[]
    for cols in [("lineage",),("source",),("family",),("lineage","source","family")]:
        parts = components(groups,cols)
        axis = "+".join(cols)
        for n,ids in enumerate(parts,1):
            for col in cols:
                val = {groups[j][col] for j in ids}
                assert not val & {r[col] for j,r in enumerate(groups) if j not in ids}
            for j in ids:
                folds.append(dict(id=groups[j]["id"],constraint=axis,block=n))
        rows.append(dict(constraint=axis,components=len(parts),sizes=" ".join(str(len(x)) for x in parts)))
    save("blocks",folds)
    save("coverage",rows)
    print(rows)
    # Deliberately bad control, never used for training or evaluation.
    rng = Random(41)
    freq = Counter()
    for _ in range(1000):
        ix = set(rng.sample(range(len(groups)),16))
        for col in ("lineage","source","family"):
            seen = {r[col] for j,r in enumerate(groups) if j not in ix}
            freq[col] += sum(groups[j][col] in seen for j in ix)
    save("overlap_control",[dict(axis=k,shared=v,total=16000,fraction=v/16000) for k,v in freq.items()])


def main():
    cells = {c["cell"]:c for c in read("cells")}
    pairs = read("pairs")
    direct = {r["id"]:r for r in pairs if r["grade"]=="direct"}
    for r in direct.values():
        verify_pair(r,cells[r["baseline_cell"]],cells[r["changed_cell"]])
    for name in ("groups","targets","inputs"):
        data = read(name)
        assert len(data)==len(direct) and {r["id"] for r in data}==set(direct)
        for row in data:
            p = direct[row["id"]]
            if name=="inputs":
                assert set(row)==set(("id task metric direction site dataset split model budget lookback horizon "
                                      "batch recipe hardware before after").split())
                assert all(v==p[k] for k,v in row.items())
            if name=="targets":
                assert all(row[k]==p[k] for k in ("baseline","changed","benefit"))
                assert int(row["sign"])==Decimal(p["benefit"]).compare(Decimal(0))
            if name=="groups":
                assert row["lineage"]==p["paper"] and row["source"]==p["dataset"]
    assert len({(r["baseline_cell"],r["changed_cell"]) for r in pairs})==len(pairs)
    assert len(read("duplicates"))==44
    for row in read("duplicates"):
        a,b = (cells[row[k]] for k in ("primary","other"))
        assert a["version"].split("v")[0]==b["version"].split("v")[0]
        assert (a["row"],a["column"])==(b["row"],b["column"])
        assert (row["disposition"]=="collapse")==(
            (a["reported"],a["auxiliary"])==(b["reported"],b["auxiliary"]))
    checks = []
    def reject(name,r,a,b):
        try:
            verify_pair(r,a,b)
        except ValueError as e:
            checks.append(dict(test=name,blocked=1,reason=str(e)))
        else:
            raise AssertionError(name)
    r = next(p for p in direct.values() if p["paper"]=="norm")
    a,b = cells[r["baseline_cell"]],cells[r["changed_cell"]]
    for key,value in [("split","test2"),("dataset","Traffic"),("metric","nMSE"),("horizon","504"),
                      ("batch","64"),("direction","up"),("model","DLinear"),("repeats","1"),
                      ("budget",""),("benefit","-100"),("before","relu")]:
        reject("alter_"+key,{**r,key:value},a,b)
    for key,value in [("column","affine Normalized BP"),("row","Solar 168-24"),
                      ("reported","-"),("version","other"),("table","6")]:
        reject("cell_"+key,r,a,{**b,key:value})
    for key in ("bundle","hold","background"):
        p = next(x for x in pairs if x["grade"]==key)
        reject(key,p,cells[p["baseline_cell"]],cells[p["changed_cell"]])
    save("rejection_tests",checks)
    diagnose(read("groups"))
    counts = []
    for paper in sorted(set(r["paper"] for r in pairs)):
        ps = [r for r in pairs if r["paper"]==paper]
        c = Counter(r["grade"] for r in ps)
        gains = [Decimal(r["benefit"]) for r in ps if r["grade"]=="direct"]
        counts.append(dict(paper=paper,total=len(ps),**{k:c[k] for k in ("direct","bundle","background","hold")},
                           up=sum(x>0 for x in gains),tie=sum(x==0 for x in gains),down=sum(x<0 for x in gains)))
    save("counts",counts)
    print(len(checks),"injected mismatches blocked")
    print(len(direct),"direct records checked")


if __name__=="__main__":
    main()
