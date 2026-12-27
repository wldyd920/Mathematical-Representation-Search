"""Prospective paired comparisons. Hold-out labels never enter any candidate selection."""
from inputs import ROOT,OUT,pd,np,sys,hashlib,CACHE,TASKS,MTS,UNI,labels,save,time
from shortlist import Prior
from learn import family
from bench import run_model,metric,overlap
from sklearn.cluster import KMeans
import gc

# Related problem names and alternative versions of the same recordings.
EXCLUDE=[*TASKS,'FiftyWords','LargeKitchenAppliances','MiddlePhalanxTW','ProximalPhalanxTW']

def raw(d,part,stem='sources'):
    src=CACHE/f'{d}_{part}.ts'
    sha=pd.read_csv(OUT/(stem+'.csv')).set_index('file').loc[src.name,'sha256']
    assert hashlib.sha256(src.read_bytes()).hexdigest()==sha
    lines=src.read_text(encoding='latin1').lower().split('@data')[-1].strip().splitlines()
    rows=[s.strip().split(':') for s in lines if s.strip() and not s.startswith('#')]
    X=np.array([[np.fromstring(c.replace('?','nan'),sep=',') for c in r[:-1]] for r in rows])
    assert X.ndim==3 and X.shape[-1]>=10 and all(len(c.split(','))==X.shape[-1] for r in rows for c in r[:-1])
    missing=int(np.isnan(X).sum())
    for i,j in np.argwhere(~np.isfinite(X).all(-1)):
        seq=X[i,j]
        ok=np.flatnonzero(np.isfinite(seq))
        X[i,j]=np.interp(np.arange(len(seq)),ok,seq[ok]) if len(ok) else 0
    return X,np.array([r[-1].strip() for r in rows]),missing

def reduce_training(x,y):
    if len(x)<=1200:return x,y
    # All rows participate in class-wise prototypes. Test cases stay untouched.
    X=x.reshape(len(x),-1)
    sd=np.maximum(X.std(0),1.e-8)
    chunks=[];labs=[]
    for c in np.unique(y):
        z=X[y==c]
        n=min(len(z),max(1,round(384*len(z)/len(x))))
        cluster=KMeans(n_clusters=n,init='random',n_init=1,max_iter=12,random_state=1111).fit(z/sd)
        chunks.append(cluster.cluster_centers_*sd)
        labs.extend([c]*n)
    return np.vstack(chunks).reshape(-1,*x.shape[1:]),np.asarray(labs)

def evaluate(d,prior,k,i):
    a,b,m=raw(d,'TRAIN')
    v,t,n=raw(d,'TEST')
    assert set(t)<=set(b)
    truth=np.searchsorted(np.unique(b),t)
    r=dict(dataset=d,domain='multi' if d in MTS else 'uni',group=family(d),
           train=len(a),test=len(v),channels=a.shape[1],length=a.shape[2],
           missing=m+n,overlap=overlap(a,v),classes=len(set(b)))
    order=np.roll(['prediction','fixed','full','legacy'],i%4).tolist()
    r['order']='|'.join(order)
    spec=[];ranks=[]
    for how in order:
        gc.collect()
        start=time.perf_counter()
        x,y=reduce_training(a,b)
        Y=labels(y)
        pre=time.perf_counter()-start
        if how=='legacy':
            outputs,stats,_=run_model(d,x,Y,v)
            pred=outputs['F']
            info=dict(chosen='11F',families=25,forms=stats['forms'],rank_s=0.,
                      features_s=stats['bank_s'],solve_s=stats['search_s']+stats['mix_s'],
                      core_s=stats['seconds'],leading=stats['leading'],gap=stats['gap'])
        else:
            pred,info,detail,ranking=prior.score(x,Y,v,k,how)
            if how=='prediction':
                for w in detail:w['dataset']=d
                spec=detail
                ranks=[dict(dataset=d,rank=j+1,op=name,score=s,chosen=j<k) for j,(name,s) in enumerate(ranking)]
        assert pred.shape==(len(v),Y.shape[1])
        r['fit_rows']=len(x)
        r[how]=metric(pred,truth)
        r[how+'_s']=pre+info['core_s']
        r[how+'_pre_s']=pre
        for key,value in info.items():r[how+'_'+key]=value
    print(d,'prior/fixed/12/11F',*(round(r[j],2) for j in ['prediction','fixed','full','legacy']),
          'speed',round(r['legacy_s']/r['prediction_s'],2),flush=True)
    return r,spec,ranks

def main(tag,k):
    start=time.perf_counter()
    model=Prior(EXCLUDE)
    fit_s=time.perf_counter()-start
    assert not set(model.sources)&set(TASKS)
    rows=[];weights=[];rank=[]
    group=MTS if tag=='multi' else UNI
    for i,d in enumerate(group):
        item,coeff,scores=evaluate(d,model,k,i)
        item['offline_fit_s']=fit_s;item['offline_datasets']=len(model.sources)
        rows.append(item);weights.extend(coeff);rank.extend(scores)
        save(rows,tag);save(weights,tag+'_weights');save(rank,tag+'_ranking')
if __name__=='__main__':
    from settings import K
    for tag in sys.argv[1:]:
        assert tag in ('multi','uni')
        main(tag,K)
