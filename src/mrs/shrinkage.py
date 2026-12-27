"""Exploratory controls for useful nonlinearities and recommendation uncertainty."""
from tasks import np, pd, save, origin, DEVELOPMENT, RES
from diagnose import G, PAIR, FIX, read_data, index_value, MAIN, SLIM, variant, rollup, summarize
from regress import Regression, scores, weight_groups
from effects import OPTIONS
from stats_mrs import cvfolds, contrast
from sklearn.ensemble import ExtraTreesRegressor

TREES = ('data','structure','euclidean','behavior','cka','residual','id')


def fit_tree(blocks,train,t,G):
    # Same total weights per source. One designated pair and 11 varying pairs per split.
    rng = np.random.default_rng(1221)
    x = variant(blocks,TREES,train)
    order = rng.random(x.shape[:3])
    order[:,:,PAIR]=-1
    j = np.argsort(order,axis=-1)[:,:,:12]
    xx = np.take_along_axis(x,j[...,None,None],axis=2)
    w = weight_groups(G[train])
    yy = np.take_along_axis(t[train],j[...,None,None],axis=2)
    # Standardize the targets by fixed measurement units for simultaneous learning.
    goal = np.stack([yy[...,0]/6,yy[...,1],yy[...,2]/6,yy[...,3]/3],axis=-1)
    tree=ExtraTreesRegressor(n_estimators=96,max_depth=10,min_samples_leaf=32,max_features=.35,
                             random_state=1215,n_jobs=1)
    tree.fit(xx.reshape(-1,xx.shape[-1]),goal.reshape(-1,goal.shape[-1]),
             sample_weight=np.repeat(w,np.prod(xx.shape[1:-1])))
    return tree


def predict_tree(model,x):
    return model.predict(x.reshape(-1,x.shape[-1])).reshape(x.shape[:-1]+(4,))*[6,1,6,3]


def pool(model,indices,groups,names=MAIN):
    folds = list(cvfolds(groups[indices]))
    sample = [model.fit(indices[a],names) for _,a,_ in folds]
    return np.stack(sample)


def main():
    blocks,t,y,pp,aa,pr,c = read_data()
    reg = Regression(blocks,t,G)
    rows,unc=[],[]
    for fold,tr,te in cvfolds(G):
        x=variant(blocks,MAIN,te)
        Y,P,C=y[te],pp[te],c[te][:,:,OPTIONS]
        def report(k,s):
            rollup(rows,fold,te,k,s,Y,P,C,'followup')
        for lam in [.01,.15,1.,5.,20.]:
            coef = reg.fit(tr,MAIN,ridge=lam)
            q = scores(x,coef)
            report('joint_'+str(lam),q['joint'])
            report('rank_'+str(lam),q['rank'])
        tree=fit_tree(blocks,tr,t,G)
        raw=predict_tree(tree,variant(blocks,TREES,te))
        for j,k in enumerate(['gain','rank','error']):
            report('tree_'+k,raw[...,j])
        report('tree_joint',raw[...,0]+4*raw[...,1])
        bag=pool(reg,tr,G)
        pred=np.stack([scores(x,coef)['gain'] for coef in bag])
        mu,sd=pred.mean(0),pred.std(0,ddof=1)
        report('mean_subsets',mu)
        report('pessimistic',mu-sd)
        prior=np.tensordot(weight_groups(G[tr]),y[tr].mean(1),axes=1)
        report('shrink_to_prior',.25*mu+.75*prior)
        # Prediction spread is only a heuristic until error coverage is measured.
        err=np.abs(mu-(Y-P[...,None]))
        for i,j in enumerate(te):
            for high in [False,True]:
                mask=sd[i] > np.median(sd[i])
                if not high:
                    mask=~mask
                unc.append(dict(dataset=DEVELOPMENT[j],group=G[j],spread='high' if high else 'low',
                                mae=err[i][mask].mean(),std=sd[i][mask].mean(),
                                coverage=(err[i][mask]<=1.96*sd[i][mask]).mean()))
        print(fold,flush=True)
    df,summary=summarize(rows,'nonlinear')
    z=save(unc,'12/uncertainty')
    print(z.groupby(['group','spread']).mean(numeric_only=True).groupby('spread').mean().round(3))
    print(summary[['regret','pair_acc','rho']].round(3))
    w=df.pivot(index=['dataset','group'],columns='method',values='regret').reset_index()
    save([contrast(w,j,'joint_0.15') for j in df.method.unique() if j!='joint_0.15'],'12/nonlinear_contrasts')


if __name__=='__main__':
    main()
