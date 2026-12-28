"""Frozen selection and costly train-only search. Never attaches outer TEST truth."""
import time
import json
import threading
import sys
from pathlib import Path
import psutil
import torch
from threadpoolctl import threadpool_limits
from shared import WORK,OUT,table,save,seedof,np,pd,digest,shafile
from panel25 import PANEL,DATASET_SEED,hashes,splits,train,query
from mrs25 import design,fit_full,infer_chunks,instructions
from execute import TrialBank,warm
from programs import Program

PREFIX=OUT/'25'
METHODS=['D','A','uniform','fixed','raw_boost','D_search','uniform_search','D_vote','uniform_vote']


def name(d,k):
    return '25/'+d+'/'+k


def available(d):
    return all((WORK/'holdout'/(d+'_'+q+'.ts')).exists() for q in ('TRAIN','TEST'))


def file(d,k):
    return PREFIX/d/(k+'.csv')


def diverse(ps):
    chosen=[]
    heads=set()
    for p in ps:
        if p.head not in heads:
            chosen.append(p)
            heads.add(p.head)
    return (chosen+[p for p in ps if p not in chosen])[:4]


def shortlist(d):
    print('design',d,flush=True)
    x,y,classes,meta=train(d)
    keys=hashes(x)
    plans={}
    estimates=[]
    charge=[]
    for method in ['D','A','uniform']:
        start=time.perf_counter()
        rows=design(x,y,'A' if method=='A' else 'D',DATASET_SEED,method=='uniform')
        elapsed=time.perf_counter()-start
        charge.append(dict(method=method,design_seconds=elapsed))
        estimates.extend([dict(method=method,**r) for r in rows])
        plans[method]=[Program.read(r['program']) for r in rows]
    save(name(d,'forecasts'),estimates)
    save(name(d,'design_cost'),charge)
    fixed=Program(3,-1,0,1)
    assert table('22/measurements').query('seen==1').groupby('program').accuracy.mean().idxmax()==fixed.code
    plans['fixed']=[fixed]
    plans['raw_boost']=[Program(0,-1,0,3)]
    subset={m:diverse(plans[m]) for m in ['D','uniform']}
    runners=sorted(set(subset['D']+subset['uniform']))
    perf={}
    inner=[]
    for r in range(3):
        a,b=splits(y,keys,DATASET_SEED+r)
        trials=TrialBank(x[a],y[a],x[b])
        for p in runners:
            labels,s=trials.fit_one(p)
            n,hits=len(b),int(np.sum(labels==y[b]))
            perf.setdefault(p,[]).append(hits/n)
            inner.append(dict(program=p.code,repeat=r,fit_n=len(a),n=n,hits=hits,**s,
                train_hash=digest(a.astype('<i8').tobytes()),validation_hash=digest(b.astype('<i8').tobytes())))
    save(name(d,'inner'),inner)
    selected=[]
    for m in METHODS[:5]:
        selected.append(dict(method=m,program=plans[m][0].code,weight=1.))
    for m,ps in subset.items():
        hit=np.array([np.mean(perf[p]) for p in ps])
        selected.append(dict(method=m+'_search',program=ps[int(hit.argmax())].code,weight=1.))
        weights=hit**4
        weights=weights/weights.sum() if weights.sum()>0 else np.ones(len(ps))*.25
        for p,w in zip(ps,weights):
            selected.append(dict(method=m+'_vote',program=p.code,weight=w))
    fits=save(name(d,'selection'),selected)
    save(name(d,'train'),[dict(**meta,classes=len(classes),distinct=len(np.unique(keys)))])
    assert set(fits.method)==set(METHODS)
    assert np.allclose(fits.groupby('method').weight.sum(),1.)
    print('selected',d,len(x),fits.program.nunique(),'programs',flush=True)


class Peak:
    """Sample the current process working set, never anything outside it."""
    def __enter__(self):
        self.proc=psutil.Process()
        self.start=self.peak=self.proc.memory_info().rss
        self.stop=threading.Event()
        def sample():
            while not self.stop.wait(.05):
                self.peak=max(self.peak,self.proc.memory_info().rss)
        self.t=threading.Thread(target=sample,daemon=True)
        self.t.start()
        return self
    def __exit__(self,*args):
        self.stop.set()
        self.t.join()


def combine(fits,preds,num_classes):
    decisions={}
    for m,rows in fits.groupby('method',sort=False):
        if len(rows)==1:
            decisions[m]=preds[rows.program.iloc[0]]
        else:
            scores=np.zeros((len(next(iter(preds.values()))),num_classes))
            for r in rows.itertuples():
                labels=preds[r.program]
                scores[np.arange(len(labels)),labels]+=r.weight
            decisions[m]=scores.argmax(1)
    return decisions


def seal(d):
    fits=table(name(d,'selection'))
    x,y,classes,meta=train(d)
    q,mt=query(d)
    if (meta['original_channels'],meta['original_steps'])!=(mt['original_channels'],mt['original_steps']):
        raise ValueError("shape mismatch")
    records=[]
    preds={}
    cache=WORK/'panel25-v2'/d
    cache.mkdir(parents=True,exist_ok=True)
    for code in sorted(fits.program.unique()):
        p=Program.read(code)
        output=cache/(code+'.npz')
        if not output.exists():
            with Peak() as ram:
                start=time.perf_counter()
                m,ii=fit_full(p,x,y,DATASET_SEED)
                trained=time.perf_counter()
                pred=infer_chunks(m,q)
                end=time.perf_counter()
                assert len(pred)==len(q) and np.isin(pred,np.arange(len(classes))).all()
                size=m.feature_bytes
                del m
            entry=dict(program=code,train_rows=len(ii),subset_hash=digest(ii.astype('<i8').tobytes()),
                       fit_seconds=trained-start,predict_seconds=end-trained,
                       matrix_bytes=size,base_rss=ram.start,peak_rss=ram.peak,
                       prediction_hash=digest(pred.astype('<i8').tobytes()))
            tmp=output.with_suffix('.part.npz')
            np.savez_compressed(tmp,pred=pred,log=json.dumps(entry))
            tmp.replace(output)
        with np.load(output,allow_pickle=False) as z:
            preds[code]=z['pred']
            records.append(json.loads(str(z['log'])))
        print('predicted',d,code,len(q),round(records[-1]['fit_seconds'],2),
              round(records[-1]['predict_seconds'],2),flush=True)
    decisions=combine(fits,preds,len(classes))
    save(name(d,'query'),[mt])
    save(name(d,'resources'),records)
    # Training label IDs, per-program predictions and aggregate decisions only.
    frame=pd.DataFrame(dict(row=np.arange(len(q)),**preds,**decisions))
    loc=PREFIX/d/'predictions.csv.gz'
    frame.to_csv(loc,compression=dict(method='gzip',mtime=0),index=False,lineterminator='\n')
    keys=['forecasts','design_cost','inner','selection','train','query','resources']
    save(name(d,'seal'),[dict(file=f.name,sha256=shafile(f)) for f in [file(d,k) for k in keys]+[loc]])
    print('sealed',d,shafile(loc),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        warm()
        for d in sys.argv[2:] or PANEL:
            if sys.argv[1]=='available':
                if not available(d) or file(d,'seal').exists():
                    continue
                if not file(d,'selection').exists():
                    shortlist(d)
                seal(d)
            else:
                {'design':shortlist,'seal':seal}[sys.argv[1]](d)
