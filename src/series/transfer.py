"""Prospective transfer of the two leading covariance expressions on fresh tasks."""
from bench import data,run_model,metric,np,pd,save,OUT,time
from compose import average,gram,units,bands,logcov,solve_grid,ALPHAS
from compare import compare
from dataio import T

def fixed(x,Y,v):
    start=time.perf_counter()
    def cov(x):return logcov(x)
    def delta(x):return logcov(np.diff(x))
    def unit(x):return logcov(units(x))
    C,D,U,B=[gram(f(x),f(v)).scale() for f in [cov,delta,unit,bands]]
    out={}
    for name,g in [('raw_cov',C),('pair',average([D,U])),('triple',average([D,U,B]))]:
        _,a,_,dual,mu=solve_grid(g.k,Y,ALPHAS)
        out[name]=g.l@dual+mu,a
    return out,time.perf_counter()-start

def main():
    rows=[];weights=[]
    for d in ['EyesOpenShut',*T]:
        x,Y,v,t=data(d,'transfer' if d in T else 'g')
        p,r,det=run_model(d,x,Y,v)
        other,sec=fixed(x,Y,v)
        r.update({k:metric(z,t) for k,z in p.items()})
        for name,(scores,alpha) in other.items():
            r[name]=metric(scores,t)
            r[name+'_alpha']=alpha
        r['cov_mass']=sum(z['weight'] for z in det if 'C' in z['formula'] or 'bands(' in z['formula'])
        r['cov_s']=sec
        print(d,[(m,round(r[m],3)) for m in ('C','E','F','raw_cov','pair','triple','cov_mass')],flush=True)
        if d in T:
            rows.append(r);weights+=det
        else:
            np.testing.assert_allclose(other['triple'][0],p['E'],atol=1e-7)
            save([r],'eye_fixed')
    save(rows,'transfer');save(weights,'transfer_weights')
    compare('transfer')
if __name__=='__main__':main()
