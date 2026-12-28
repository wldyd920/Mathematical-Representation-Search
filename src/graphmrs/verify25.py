"""Check the frozen inputs, choices and predictions without reading any outer labels."""
import sys
from shared import WORK,OUT,HERE,shafile,save,table,digest,np,pd
from panel25 import PANEL,DATASET_SEED,train,query,hashes,splits
from mrs25 import design,limit,WEIGHTS
from outer25 import name,METHODS,combine,diverse
from programs import Program
from threadpoolctl import threadpool_limits
import torch


def idhash(v):
    return digest(np.asarray(v,dtype='<i8').tobytes())


def locked(d):
    base=OUT/'25'/d
    files=table(name(d,'seal'))
    required={'forecasts.csv','design_cost.csv','inner.csv','selection.csv','train.csv',
              'query.csv','resources.csv','predictions.csv.gz'}
    assert set(files.file)==required and len(files)==len(required)
    for f in files.itertuples():
        assert shafile(base/f.file)==f.sha256,(d,f.file)
    if d==PANEL[0]:
        aux=table(name(d,'sensitivity')).iloc[0]
        assert aux.file=='full.csv.gz' and shafile(base/aux.file)==aux.sha256
        assert aux.program=='00.01.1.2' and aux.trees==300 and aux.test_max_error==0
    return base


def read_frozen(d):
    base=locked(d)
    fits=table(name(d,'selection'))
    assert set(fits.method)==set(METHODS)
    assert np.allclose(fits.groupby('method').weight.sum(),1)
    assert not fits.duplicated(['method','program']).any()
    res=table(name(d,'resources'))
    assert len(res)==res.program.nunique() and set(res.program)==set(fits.program)
    pred=pd.read_csv(base/'predictions.csv.gz')
    n=int(table(name(d,'query')).n.item())
    k=int(table(name(d,'train')).classes.item())
    assert np.array_equal(pred.row,np.arange(n))
    assert set(pred.columns)=={'row',*METHODS,*res.program}
    vals=pred.drop(columns='row').values
    assert vals.dtype.kind in 'iu' and vals.min()>=0 and vals.max()<k
    labels={}
    for r in res.itertuples():
        labels[r.program]=pred[r.program].values
        assert idhash(labels[r.program])==r.prediction_hash
    for m,v in combine(fits,labels,k).items():
        assert np.array_equal(v,pred[m])
    if d==PANEL[0]:
        extra=pd.read_csv(base/'full.csv.gz')
        assert np.array_equal(extra.row,pred.row)
        assert extra.D_full.dtype.kind in 'iu' and extra.D_full.between(0,k-1).all()
        pred['D_full']=extra.D_full
    return pred,fits,res


def verify(d):
    pred,fits,res=read_frozen(d)
    x,y,classes,train_info=train(d)
    v,query_info=query(d)
    for k,info in [('train',train_info),('query',query_info)]:
        one=table(name(d,k)).iloc[0]
        assert all(one[c]==z for c,z in info.items())
    assert len(v)==len(pred)
    assert len(classes)==table(name(d,'train')).classes.item()
    for r in res.itertuples():
        head=Program.read(r.program).head
        ii=limit(y,4096 if head<2 else 16384,DATASET_SEED)
        assert len(ii)==r.train_rows and idhash(ii)==r.subset_hash
    f=table(name(d,'forecasts'))
    chosen=fits.groupby('method').program.agg(list)
    fixed=table('22/measurements').query('seen==1').groupby('program').accuracy.mean().idxmax()
    assert chosen['fixed']==[fixed] and chosen['raw_boost']==['00.-1.0.3']
    inn=table(name(d,'inner'))
    keys=hashes(x)
    assert len(np.unique(keys))==table(name(d,'train')).distinct.item()
    assert not inn.duplicated(['program','repeat']).any() and inn.hits.between(0,inn.n).all()
    assert inn.groupby('program').size().eq(3).all()
    for j in range(3):
        a,b=splits(y,keys,DATASET_SEED+j)
        group=inn[inn.repeat==j]
        assert group.train_hash.eq(idhash(a)).all() and group.validation_hash.eq(idhash(b)).all()
        assert group.fit_n.eq(len(a)).all() and group.n.eq(len(b)).all()
    for method in ('A','D','uniform'):
        saved=f[f.method==method].sort_values('rank')
        assert len(saved)==saved.program.nunique()==16
        rows=design(x,y,'A' if method=='A' else 'D',DATASET_SEED,method=='uniform')
        assert saved.program.tolist()==[r['program'] for r in rows]
        for key in ('score','expected_accuracy','policy'):
            assert np.allclose(saved[key],[r[key] for r in rows],atol=2.e-6)
        assert chosen[method]==[saved.program.iloc[0]]
        if method=='A':
            continue
        subset=[p.code for p in diverse([Program.read(s) for s in saved.program])]
        assert chosen[method+'_vote']==subset
        # Preserve the exact evaluation order for ties.
        acc=np.array([(inn[inn.program==p].hits/inn[inn.program==p].n).to_numpy().mean() for p in subset])
        assert chosen[method+'_search']==[subset[int(acc.argmax())]]
        w=acc**4
        w=w/w.sum() if w.sum() else np.ones(4)*.25
        assert np.allclose(fits.loc[fits.method==method+'_vote','weight'],w)
    assert set(inn.program)==set(chosen['D_vote']+chosen['uniform_vote'])
    check=dict(dataset=d,programs=len(res),n=len(v),forecasts=len(f),inner=len(inn),
               prediction_hashes=len(res),aggregate_decisions=len(METHODS)*len(v),
               sha256=shafile(OUT/'25'/d/'seal.csv'),**WEIGHTS)
    print('verified before scoring',d,len(v),len(res),flush=True)
    return check


def all_locked():
    cert=table('25/verified')
    assert cert.dataset.tolist()==PANEL
    for row in cert.itertuples():
        base=locked(row.dataset)
        assert row.sha256==shafile(base/'seal.csv')
        for arm in ('A','D'):
            assert WEIGHTS[arm]==shafile(HERE/(arm+'.npz'))==getattr(row,arm)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        rows=[verify(d) for d in sys.argv[1:] or PANEL]
    if not sys.argv[1:]:
        save('25/verified',rows)
        all_locked()
