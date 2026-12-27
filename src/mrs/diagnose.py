"""Stage 12.1-4: group-held-out prognosis of marginal gains and explicit objective controls."""
from tasks import np, pd, RES, CACHE, DEVELOPMENT, origin, time, save, FIXED, NAMES, sys
from effects import SEEDS,EX,OPTIONS,PAIRS,TRIPLES,path
from context import DATA
from regress import MAIN,DEPENDENCE,columns,design,relative,Regression,verify_ranking,scores,weight_groups
from stats_mrs import contrast, cvfolds
from scipy.stats import rankdata
from scipy.spatial.distance import cdist

G = np.array([origin(d) for d in DEVELOPMENT])
SLIM = ('data','structure','behavior','cka','residual')
PAIR = PAIRS.index(tuple(sorted([NAMES.index(t) for t in ('motif','blocks')])))
FIX = TRIPLES.index(tuple(sorted([NAMES.index(t) for t in FIXED])))
ACTIONS = np.arange(12)


def read_data():
    groups = {}
    t,y,pp,aa,pr,actual = [],[],[],[],[],[]
    for i,d in enumerate(DEVELOPMENT):
        for seed in SEEDS:
            with np.load(DATA/f'{d}_{seed}.npz',allow_pickle=False) as z:
                for k in z.files:
                    v = z[k]
                    if k not in groups:
                        groups[k] = np.empty((len(G),2,*v.shape),np.float32)
                    groups[k][i,SEEDS.index(seed)] = v
            with np.load(path(d,seed),allow_pickle=False) as z:
                acc = z['correct']/int(z['validation'])*100.
                r = (z['risk']**2).sum(-1).mean(-1)
                mse = z['sse']
                cost = np.log(np.maximum(1e-6,z['cost']))
                gain = acc[EX]-acc[12:78,None]
                err = (mse[12:78,None]-mse[EX])*100
                t.append(np.stack([gain,relative(gain),err,cost[OPTIONS],acc[EX],
                                   acc[OPTIONS],-r[OPTIONS]*100],axis=-1))
                y.append(acc[EX])
                pp.append(acc[12:78])
                aa.append(acc)
                pr.append(r[:12])
                actual.append(np.exp(cost))
    def shaped(xs):
        return np.array(xs).reshape((len(G),2)+xs[0].shape)
    return columns(groups), *(shaped(v) for v in (t,y,pp,aa,pr,actual))


def index_value(v,ix):
    return np.take_along_axis(v,ix[...,None],axis=-1)[...,0]


def rank_corr(a,b):
    x,y = (rankdata(z,axis=-1)-5.5 for z in (a,b))
    return (x*y).sum(-1)/np.maximum(1.e-8,np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1))


def rollup(records,fold,inds,method,pred,y,pair,cost,kind='strategy'):
    s = pred.argmax(-1)
    chosen = index_value(y,s)
    best = y.max(-1)
    c = index_value(cost,s)
    rh = rank_corr(pred,y)
    for i,j in enumerate(inds):
        records.append(dict(dataset=DEVELOPMENT[j],group=G[j],fold=fold,type=kind,method=method,
                    acc=chosen[i].mean(),gain=(chosen[i]-pair[i]).mean(),
                    regret=(best[i]-chosen[i]).mean(),hit=(abs(best[i]-chosen[i])<1.e-9).mean(),
                    rho=rh[i].mean(),candidate_ms=c[i].mean()*1e3,
                    pair_gain=(chosen[i,:,PAIR]-pair[i,:,PAIR]).mean(),
                    pair_acc=chosen[i,:,PAIR].mean(),pair_selected='|'.join(NAMES[k] for k in OPTIONS[PAIR,s[i,:,PAIR]])))


def summarize(rows,stem):
    frame = save(rows,'12/'+stem+'_tasks')
    metrics = ['acc','gain','regret','hit','rho','candidate_ms','pair_gain','pair_acc']
    grouped = frame.groupby(['method','group'])[metrics].mean().groupby('method').mean().sort_values('regret')
    save(grouped.reset_index(),'12/'+stem+'_summary')
    return frame,grouped


def variant(blocks,names,idx):
    return design({k:blocks[k][idx] for k in names},names)


def studies(b,t,y,pp,aa,pr,c):
    rows,quality,global_rows,tail = [],[],[],[]
    reg = Regression(b,t,G)
    variants = {
        'all_flat':MAIN,
        'all_hyperbolic':tuple('poincare' if k=='euclidean' else k for k in MAIN),
        'no_distance':tuple(k for k in MAIN if k!='euclidean'),
        'no_explicit_data':tuple(k for k in MAIN if k not in ('data','interaction')),
        'no_structure':tuple(k for k in MAIN if k not in ('interaction','structure','euclidean')),
        'no_similarity':tuple(k for k in MAIN if k not in DEPENDENCE),
        'no_residual':tuple(k for k in MAIN if k!='residual'),
        'no_behavior':tuple(k for k in MAIN if k in ('data','structure','euclidean')),
        'id':('id',),'id_and_data':('id','data','behavior'),'slim':SLIM,
        'no_interactions':tuple(k for k in MAIN if k!='interaction')}
    for key in DEPENDENCE:
        variants['drop_'+key] = tuple(k for k in MAIN if k!=key)
    for fold,tr,te in cvfolds(G):
        w = weight_groups(G[tr])
        Y,P,C = y[te],pp[te],c[te][:,:,OPTIONS]
        def report(key,pred,kind='strategy'):
            rollup(rows,fold,te,key,pred,Y,P,C,kind)
        def broadcast(arr):
            return np.broadcast_to(arr,Y.shape)
        report('fixed_per_pair',broadcast(np.tensordot(w,y[tr].mean(1),axes=1)))
        report('fixed_single',broadcast(np.tensordot(w,aa[tr,:,:12].mean(1),axes=1)[OPTIONS]))
        report('press_measured',-pr[te][:,:,OPTIONS],'costly')
        report('validation_single_oracle',aa[te][:,:,OPTIONS],'diagnostic')
        report('validation_triple_oracle',Y,'diagnostic')
        report('random_seeded',np.random.default_rng(1219+fold).uniform(size=Y.shape))
        for key in DEPENDENCE:
            report('dissimilar_'+key,-b[key][te,...,0],'heuristic')
            report('similar_'+key,b[key][te,...,0],'heuristic')
        for j,n in enumerate(('centered','offdiag','cross','contrast')):
            report('residual_'+n,b['residual'][te,...,j],'heuristic')
        report('behavior_target',b['behavior'][te,...,1],'heuristic')
        for name,names in variants.items():
            x = variant(b,names,te)
            coef = reg.fit(tr,names)
            p = scores(x,coef)
            report(name,p['joint'],'ablation')
            if name!='all_flat':
                continue
            for k,v in p.items():
                if k not in ('joint','cost'):
                    report('objective_'+k,v,'objective')
            # Unlike mean performance, selected gain has winner's bias.
            pred = p['gain']
            picked = p['joint'].argmax(-1)
            actual = Y-P[...,None]
            q = index_value(pred,picked)
            u = index_value(actual,picked)
            for ii,j in enumerate(te):
                quality.append(dict(dataset=DEVELOPMENT[j],group=G[j],fold=fold,
                    gain_mae=np.mean(abs(pred[ii]-actual[ii])),zero_mae=np.mean(abs(actual[ii])),
                    accuracy_mae=np.mean(abs(p['absolute'][ii]-Y[ii])),
                    pair_accuracy_mae=np.mean(abs(Y[ii]-P[ii,...,None])),
                    cost_log_mae=np.mean(abs(p['cost'][ii]-np.log(C[ii]))),
                    chosen_pred=q[ii].mean(),chosen_real=u[ii].mean(),
                    chosen_error=np.mean(abs(q[ii]-u[ii])),
                    all_change=actual[ii].mean(),oracle_gain=actual[ii].max(-1).mean(),
                    possible=np.mean(actual[ii].max(-1)>1.e-9)))
            for threshold in [0.,.5,1.,2.]:
                use = q>threshold
                for ii,j in enumerate(te):
                    tail.append(dict(dataset=DEVELOPMENT[j],group=G[j],threshold=threshold,
                        chosen=use[ii].mean(),true_gain=(u[ii]*use[ii]).mean(),
                        fraction_helped=(u[ii]*use[ii]>1.e-9).mean(),
                        fraction_harmed=(u[ii]*use[ii]<-1.e-9).mean()))
            for ii,j in enumerate(te):
                base = aa[j,:,78:]
                for label,acc in {
                    'fixed3':base[:,FIX],
                    'fixed_pair':P[ii,:,PAIR],
                    'change_third':P[ii,:,PAIR]+u[ii,:,PAIR],
                    'change_if_positive':P[ii,:,PAIR]+u[ii,:,PAIR]*(q[ii,:,PAIR]>0.),
                    'oracle_single_remaining':aa[j,np.arange(2)[:,None],OPTIONS[PAIR]].max(-1),
                    'mean_random_triple':base.mean(-1),
                    'oracle_triple':base.max(-1),
                    'oracle_third':Y[ii,:,PAIR].max(-1),
                    'fixed_best_cv':base[:,np.tensordot(w,aa[tr,:,78:].mean(1),axes=1).argmax()]
                }.items():
                    global_rows.append(dict(dataset=DEVELOPMENT[j],group=G[j],fold=fold,
                                      policy=label,accuracy=acc.mean()))
        print('fold',fold,'tasks',len(te),flush=True)
    df,summary = summarize(rows,'objectives')
    print(summary[['regret','rho','gain']].round(4).to_string())
    save(quality,'12/prediction_error')
    save(tail,'12/stopping')
    z = save(global_rows,'12/triples')
    v = z.groupby(['policy','group']).accuracy.mean().groupby('policy').mean()
    print(v.to_string())
    wide = df.pivot(index=['dataset','group'],columns='method',values='regret').reset_index()
    save([contrast(wide,j,'all_flat') for j in df.method.unique() if j!='all_flat'],'12/contrasts')


def size_curves(blocks,t,y):
    b = {k:blocks[k] for k in SLIM}
    train = Regression(b,t,G)
    xyz = b['data'][:,:,0,0].mean(1).astype(float)
    entries=[]
    for fold,tr,te in cvfolds(G):
        rng = np.random.default_rng(1230+fold)
        a = (xyz-xyz[tr].mean(0))/np.maximum(xyz[tr].std(0),1.e-6)
        pairwise = cdist(a[tr],a[tr])
        # A training-set medoid followed by max-min coverage, without seeing target labels.
        cover = [pairwise.sum(0).argmin()]
        while len(cover)<len(tr):
            distance = pairwise[:,cover].min(1)
            distance[cover] = -1
            cover.append(distance.argmax())
        diverse = tr[cover]
        choices = {**{'diverse':diverse}, **{f'random{i}':rng.permutation(tr) for i in range(3)}}
        budget = [10,20,40,60,85,len(tr)]
        fitted = {}
        for j in te:
            x = design({k:v[j] for k,v in b.items()},SLIM)
            near = tr[np.argsort(np.linalg.norm(a[tr]-a[j],axis=1),kind='stable')]
            for name,order in {**choices,'near':near,'far':near[::-1]}.items():
                for size in budget:
                    idx = np.sort(order[:size])
                    key = tuple(idx)
                    if key not in fitted:
                        fitted[key]=train.fit(idx,SLIM)
                    result = scores(x,fitted[key])['joint']
                    value = index_value(y[j],result.argmax(-1))
                    entries.append(dict(dataset=DEVELOPMENT[j],group=G[j],fold=fold,order=name,
                        n=size,budget=str(size) if size<len(tr) else 'all_train',sources=len(set(G[idx])),
                        regret=(y[j].max(-1)-value).mean(),accuracy=value.mean()))
        print('learning curve fold',fold,flush=True)
    z = save(entries,'12/curves')
    z['order'] = z['order'].str.replace(r'\d+$','',regex=True)
    g = z.groupby(['budget','order','group'])[['regret','sources']].mean().groupby(['order','budget']).mean()
    print(save(g.reset_index(),'12/curve_summary').pivot(index='budget',columns='order',values='regret'))


if __name__=='__main__':
    verify_ranking()
    data = read_data()
    if 'objectives' in sys.argv:
        studies(*data)
    if 'size' in sys.argv:
        size_curves(*data[:3])
