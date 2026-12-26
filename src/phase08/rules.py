from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/phase05"))
from bench import read,save,np,pd,torch,nn,F,SEEDS,OPS,source,split,tasks,time
from predict import SIG,NAMES,bootstrap
sys.path.insert(0,str(ROOT/"src/phase07"))
from network import Network

RULES=("plain","adaptive","fixed","decay","adamw")
STARTS=(211,331,443)


def objective(logits,y,rule,i,steps):
    if rule=="fixed":
        return F.cross_entropy(logits,y,label_smoothing=.1)
    if rule=="decay":
        return F.cross_entropy(logits,y,label_smoothing=.15*(steps-i)/(steps-1))
    if rule=="adaptive":
        z=logits.log_softmax(1)
        correct=z.gather(1,y[:,None]).squeeze(1)
        floor=1/z.shape[1]
        eps=.15*((correct.detach().exp()-floor)/(1-floor)).clamp(0,1)
        return -((1-eps)*correct+eps*z.mean(1)).mean()
    assert rule in ("plain","adamw")
    return F.cross_entropy(logits,y)


def diagnostics(out,y):
    p=out.softmax(1)
    conf,pred=p.max(1)
    correct=(pred==y).double()
    brier=(p-F.one_hot(y,p.shape[1])).square().sum(1).mean().item()
    group=(conf*10).long().clamp(0,9)
    ece=sum(abs((correct-conf)[group==i].sum().item()) for i in range(10))/len(y)
    return dict(accuracy=100*correct.mean().item(),nll=F.cross_entropy(out,y).item(),
                brier=brier,ece=ece)


def fit(d,arch,act,rule,seed,steps=32):
    torch.manual_seed(seed)
    x,y,v,t=d
    model=Network(x.shape[1],int(y.max()+1),act,arch)
    opt=(torch.optim.AdamW if rule=="adamw" else torch.optim.Adam)(model.parameters(),lr=.01)
    rows=[]
    elapsed=0
    start=time.perf_counter()
    for i in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        loss=objective(model(x),y,rule,i,steps)
        loss.backward()
        opt.step()
        if i in (8,16,steps):
            elapsed+=time.perf_counter()-start
            with torch.no_grad():
                row=diagnostics(model(v),t)
            assert np.isfinite(list(row.values())).all()
            rows.append(dict(seed=seed,rule=rule,step=i,ms=elapsed*1000,**row))
            start=time.perf_counter()
    return rows,model


def main():
    rows=[]
    warm=(torch.randn(16,3),torch.arange(16)%2)
    fit(warm+warm,"shallow","relu","plain",42)
    for i,f in enumerate(tasks()):
        d=split(f)
        for seed in STARTS:
            for rule in np.random.default_rng(i+seed).permutation(RULES):
                results,_=fit(d,"shallow","relu",rule,seed)
                rows.extend(dict(dataset=f.name,group=source(f.name),**r) for r in results)
    save("08","trials",rows)
    metrics=["accuracy","nll","brier","ece","ms"]
    g=pd.DataFrame(rows).groupby(["group","step","rule"])[metrics].mean()
    macro=g.groupby(["step","rule"]).mean().reset_index()
    save("08","macro",macro)
    records=[]
    for step in (8,16,32):
        for metric in metrics:
            w=g.xs(step,level="step")[metric].unstack()
            for rule in RULES[1:]:
                delta=(w[rule]-w.plain)*(1 if metric=="accuracy" else -1)
                mean,lo,hi=bootstrap(delta)
                records.append(dict(step=step,rule=rule,metric=metric,gain=mean,low=lo,high=hi,
                                    win=sum(delta>1e-6),loss=sum(delta< -1e-6)))
    save("08","paired",records)
    print(macro.round(5).to_string(index=False))
    print(pd.DataFrame(records).query("step==32 and rule=='adaptive'").to_string(index=False))


if __name__=="__main__":
    main()
