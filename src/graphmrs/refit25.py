"""Replay the already selected D via the user-facing API from unprojected inputs."""
import sys
import gc
from threadpoolctl import threadpool_limits
from shared import OUT,table,save,np,digest,pd
from mrs25 import design_and_fit,infer_chunks,prepared,torch
from panel25 import PANEL,DATASET_SEED,file
from verify25 import read_frozen


def decode(dataset,split):
    info=table(f'25/{dataset}/'+('train' if split=='TRAIN' else 'query')).iloc[0]
    series=np.empty((int(info.n),int(info.original_channels),int(info.original_steps)),dtype='f4')
    names=[]
    n=0
    with file(dataset,split).open('rb') as src:
        for line in src:
            if line.strip().lower().startswith(b'@data'):
                break
        for line in src:
            if not line.strip() or line.lstrip().startswith(b'#'):
                continue
            x,b=line.rsplit(b':',1)
            if split=='TRAIN':
                names.append(b.strip().lower().decode('latin1'))
            del b,line
            values=np.fromstring(x.replace(b'?',b'nan').replace(b':',b','),sep=',',dtype='f4')
            series[n]=values.reshape(series.shape[1:])
            n+=1
    assert n==len(series)
    if split=='TEST':
        assert not names
    return series,np.asarray(names)


def run(d):
    locked,selection,resources=read_frozen(d)
    tr,lab=decode(d,'TRAIN')
    report,m=design_and_fit(tr,lab,state='D',seed=DATASET_SEED)
    del tr,lab
    query,_=decode(d,'TEST')
    preds=infer_chunks(m,prepared(query),step=113)
    assert preds.shape==locked.D.shape
    want=table(f'25/{d}/forecasts')
    codes=want[want.method=='D'].sort_values('rank').program.to_list()
    actual=[c['program'] for c in report['candidates']]
    row=dict(dataset=d,program=report['program'],ordered_matches=sum(a==b for a,b in zip(codes,actual)),
             test=len(preds),agreement=int((preds==locked.D.to_numpy()).sum()),
             prediction_sha256=digest(preds.astype('<i8').tobytes()))
    assert report['program']==selection[selection.method=='D'].program.item()==codes[0]
    assert actual==codes and len(actual)==16 and row['test']==row['agreement']
    assert resources[resources.program==codes[0]].prediction_hash.item()==row['prediction_sha256']
    save(f'25/refits/{d}',[row])
    print('reproduced',d,row['ordered_matches'],row['agreement'],flush=True)


def collect():
    files=[table('25/refits/'+d) for d in PANEL]
    summary=save('25/refit',pd.concat(files,ignore_index=True))
    assert summary.dataset.to_list()==PANEL
    for d,r in zip(PANEL,summary.itertuples()):
        pred,sel,res=read_frozen(d)
        assert r.ordered_matches==16 and len(pred)==r.test==r.agreement
        assert digest(pred.D.to_numpy(dtype='<i8').tobytes())==r.prediction_sha256
        assert r.program==sel[sel.method=='D'].program.item()
    print('reproduced forecasts and predictions',summary.ordered_matches.sum(),summary.agreement.sum())


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if sys.argv[1:]==['collect']:
            collect()
        else:
            for task in sys.argv[1:] or PANEL:
                run(task)
                gc.collect()
            if not sys.argv[1:]:
                collect()
