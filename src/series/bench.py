"""Predict without access to held-out targets. Reuse the frozen rule across tasks."""
from compose import atoms,extra,evaluate,data,np,pd,metric,OUT,time,save,hashlib
from mix import fit_weights,predict,detail,peak
from dataio import G,H,U
from local import fit_score
import sys,gc

def overlap(x,v):
    def digest(a):
        return hashlib.sha256(np.where(a==0,0.,a).tobytes()).digest()
    seen=set(map(digest,x))
    return sum(digest(b) in seen for b in v)

def run_model(d,x,Y,v):
    start=time.perf_counter()
    bank=atoms(x,v)
    bank.update(extra(x,v))
    mid=time.perf_counter()
    c,b,e,pool,pruned=evaluate(bank,Y)
    search=time.perf_counter()
    w,steps,gap=fit_weights(pool,(.1,))['mix0.1']
    assert abs(w.sum()-1)<1.e-8 and w.min()>=0
    scores={'C':c.scores,'D':b.scores,'E':e.scores,'F':predict(pool,w)}
    end=time.perf_counter()
    stats=dict(dataset=d,train=len(x),test=len(v),channels=x.shape[1],length=x.shape[-1],
               classes=Y.shape[1],overlap=overlap(x,v),forms=len(pool),pruned=pruned,
               bank_s=mid-start,search_s=search-mid,mix_s=end-search,seconds=end-start,
               peak_MiB=peak(),eff=1/(w@w),steps=steps,gap=gap,
               C_expr=c.formula,D_expr=b.formula,E_expr=e.formula,leading=pool[w.argmax()].formula)
    assert all(np.isfinite(a).all() for a in scores.values())
    return scores,stats,detail(d,'mix0.1',pool,w)

def benchmark(names,tag,out=None):
    rows=[];weights=[]
    for d in names:
        x,Y,v,t=data(d,tag)
        p,r,det=run_model(d,x,Y,v)
        if tag=='u':
            pred,_=fit_score(x[:,0],Y.argmax(1),v[:,0],'multi')
            r['B']=100*(pred==t).mean()
        r.update({k:metric(z,t) for k,z in p.items()})
        rows.append(r);weights.extend(det)
        print(d,'C / F',round(r['C'],3),round(r['F'],3),r['leading'],round(r['seconds'],1),flush=True)
        gc.collect()
    save(rows,out or tag);save(weights,(out or tag)+'_weights')
    print(pd.DataFrame(rows)[['C','D','E','F','seconds','overlap']].mean())

if __name__=='__main__':
    for tag in sys.argv[1:]:
        benchmark({'g':G,'h':H,'u':U}[tag],tag)
