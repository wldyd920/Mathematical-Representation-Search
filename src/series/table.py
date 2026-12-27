"""Check transfer to tables and robustness to permuting columns."""
from bench import np,pd,run_model,evaluate,save,fit_weights,metric,predict,detail
from operators import gram,labels,StandardScaler
from sklearn.datasets import load_wine,load_breast_cancer,load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import RidgeClassifier

def tab_predict(x,Y,v,d):
    sc=StandardScaler().fit(x)
    u,z=sc.transform(x),sc.transform(v)
    ranks=QuantileTransformer(n_quantiles=min(100,len(x)),random_state=1108).fit(x)
    bank={'standard':gram(u,z).scale(),'rank':gram(ranks.transform(x),ranks.transform(v)).scale()}
    for key,f in [('square',np.square),('asinh',np.arcsinh),('tanh',np.tanh)]:
        bank[key]=gram(f(u),f(z)).scale()
    _,_,_,pool,_=evaluate(bank,Y,temporal=False)
    w,_,gap=fit_weights(pool,(.1,))['mix0.1']
    return predict(pool,w),detail(d,'table',pool,w)

def main():
    results=[];spec=[]
    for d,load in [('wine',load_wine),('breast_cancer',load_breast_cancer),('digits',load_digits)]:
        X,y=load(return_X_y=True)
        x,v,a,t=train_test_split(X,y,train_size=min(400,int(.7*len(y))),random_state=1108,stratify=y)
        Y=labels(a)
        s=StandardScaler().fit(x)
        ridge=RidgeClassifier(alpha=.1*len(x)).fit(s.transform(x),a).score(s.transform(v),t)
        ix=np.random.default_rng(1108).permutation(x.shape[1])
        p,det=tab_predict(x,Y,v,d)
        q,_=tab_predict(x[:,ix],Y,v[:,ix],d)
        spec+=det
        temporal=run_model(d,x[:,None],Y,v[:,None])[0]['F']
        shuffle=run_model(d,x[:,None,ix],Y,v[:,None,ix])[0]['F']
        def changed(a,b):return int(np.sum(a.argmax(1)!=b.argmax(1)))
        row=dict(dataset=d,train=len(x),test=len(v),ridge=100*ridge,time=metric(temporal,t),
                 time_perm=metric(shuffle,t),time_changed=changed(temporal,shuffle),
                 table=metric(p,t),table_perm=metric(q,t),table_changed=changed(p,q),
                 table_score_maxdiff=abs(p-q).max())
        print(row,flush=True)
        results.append(row)
    save(results,'table');save(spec,'table_weights')
    print(pd.DataFrame(results).mean(numeric_only=True))
if __name__=='__main__':main()
