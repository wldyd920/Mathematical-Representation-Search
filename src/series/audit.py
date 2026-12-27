"""Post-hoc checks on the strongest external result. No changes to the main rule."""
from bench import data,np,pd,evaluate,run_model,predict,save,metric,OUT,atoms,extra,fit_weights
from dataio import CACHE
from scipy.stats import binomtest
from scipy.linalg import solve
from sklearn.metrics import confusion_matrix

NAME='EyesOpenShut'
def parse(split):
    raw=(CACHE/(NAME+'_'+split+'.ts')).read_text(encoding='latin1').splitlines()
    lines=[r.split(':') for r in raw if r and r[0] not in '@#']
    x=np.array([[list(map(float,c.split(','))) for c in a[:-1]] for a in lines])
    return x,np.array([int(a[-1]) for a in lines])

def kkt(k,l,Y,alpha_n):
    n=len(Y)
    b=np.block([[k+np.eye(n)*alpha_n,np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
    params=solve(b,np.vstack([Y,np.zeros((1,Y.shape[1]))]),assume_a='sym')
    return l@params[:-1]+params[-1]

def trial(x,Y,v,t,repeat,audit=None):
    bank=atoms(x,v);bank.update(extra(x,v))
    c,d,e,pool,_=evaluate(bank,Y,audit=audit)
    # Filter out every expression containing an explicit matrix-log covariance.
    # Other summaries, correlations and lag operators remain in the frozen pool.
    subset=[z for z in pool if 'C' not in z.formula and 'bands(' not in z.formula]
    def mix(a):
        w,_,_=fit_weights(a,(.1,))['mix0.1']
        return predict(a,w)
    scores={'C':c.scores,'D':d.scores,'E':e.scores,'F':mix(pool),'drop':mix(subset)}
    return dict(repeat=repeat,**{k:metric(z,t) for k,z in scores.items()}),scores

def main():
    x,Y,v,t=data(NAME,'g')
    a,b=parse('TRAIN');c,d=parse('TEST')
    for u,w in [(a,x),(b,Y.argmax(1)),(c,v),(d,t)]:np.testing.assert_array_equal(u,w)
    assert a.shape==(56,14,128) and c.shape==(42,14,128)
    weights=pd.read_csv(OUT/'g_weights.csv')
    weights=weights[weights.dataset==NAME].set_index('formula')
    errors=[];direct=np.zeros((len(v),2));seen=[]
    def check(f,g):
        alt=kkt(g.k,g.l,Y,len(x)*f.alpha)
        errors.append(abs(alt-f.scores).max())
        if f.formula in weights.index:
            assert weights.loc[f.formula,'alpha']==f.alpha
            seen.append(f.formula)
            direct[:]+=alt*weights.loc[f.formula,'weight']
            if f.formula==weights.index[0]:
                for i in range(len(x)):
                    m=np.arange(len(x))!=i
                    r=Y[i]-kkt(g.k[m][:,m],g.k[i:i+1,m],Y[m],len(x)*f.alpha)[0]
                    np.testing.assert_allclose(f.residual[i],r,atol=1.e-7)
    row,p=trial(a,Y,c,d,-1,check)
    assert set(seen)==set(weights.index) and max(errors)<1.e-7
    np.testing.assert_allclose(direct,p['F'],atol=1.e-7)
    assert abs(row['F']-pd.read_csv(OUT/'g.csv').set_index('dataset').loc[NAME,'F'])<1e-7
    ix=np.random.default_rng(1108).permutation(len(c))[:17]
    q=run_model(NAME,x,Y,v[ix])[0]
    for method in q:np.testing.assert_allclose(p[method][ix],q[method],atol=1.e-7)
    pred=p['F'].argmax(1);older=p['C'].argmax(1)
    win=((pred==t)&(older!=t)).sum();loss=((pred!=t)&(older==t)).sum()
    tn,fp,fn,tp=confusion_matrix(t,pred).ravel()
    lo,hi=binomtest(int((pred==t).sum()),len(t)).proportion_ci(method='wilson')
    audit=dict(**row,kkt_max_err=max(errors),check_count=len(errors),
               subset_max_err=abs(p['F'][ix]-q['F']).max(),merged_max_err=abs(direct-p['F']).max(),
               wins=win,losses=loss,paired_p=binomtest(int(win),int(win+loss),.5).pvalue,
               tn=tn,fp=fp,fn=fn,tp=tp,wilson_low=lo,wilson_high=hi)
    print(audit,flush=True)
    save([audit],'eye_audit')
    save([dict(row=i,truth=t[i],**{k:s[i].argmax() for k,s in p.items()}) for i in range(len(t))],'eye_predictions')
    X=np.vstack([x,v]);y=np.r_[b,d]
    rng=np.random.default_rng(1108)
    rows=[]
    for i in range(20):
        ids=np.concatenate([rng.permutation(np.flatnonzero(y==j))[:sum(d==j)] for j in (0,1)])
        tr=rng.permutation(np.setdiff1d(np.arange(len(y)),ids))
        rows.append(trial(X[tr],np.eye(2)[y[tr]],X[ids],y[ids],i)[0])
    save(rows,'eye_repeats')
    print(pd.DataFrame(rows).agg(['mean','min','max']).round(3))
if __name__=='__main__':main()
