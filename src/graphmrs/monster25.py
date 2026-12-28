"""Reconcile the five overlapping MONSTER folds. Only 'compare' loads labels."""
import hashlib
import json
import sys
import time
import requests
from shared import WORK,np,shafile,save,table,get_file

REVISIONS={
 'FordChallenge':'6230da7a73b066f08c32ecac1b20629836e49fc7',
 'Tiselac':'9f65ba4302c0f763a88da3ed1af533f699f2fc94',
 'USCActivity':'ded06eb96b677f0e0c6b17cc44f8c72c5c2dece9',
 'CrowdSourced':'18ab93f65e4151fe467ec87439b28cbeabeac77c',
 'STEW':'923edf62979de38b907b2c2ad684e3b734126bee'}
INDEX='test_indices_fold_0.txt'


def obtain(d,key):
    assert key in (d+'_X.npy',d+'_y.npy',INDEX)
    rev=REVISIONS[d]
    repo='monster-monash/'+d
    spec=get_file('refs25/'+d+'-'+rev+'.json','https://huggingface.co/api/datasets/'+repo+'/tree/'+rev)
    item=next(f for f in json.loads(spec.read_text(encoding='utf8')) if f['path']==key)
    url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{key}'
    size=item['size']
    rel='refs25/mon/'+d+'/'+key
    if 'lfs' not in item:
        f=get_file(rel,url,size=size)
        assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+f.read_bytes()).hexdigest()==item['oid']
        return f
    f=WORK/rel
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix('.download')
    if not f.exists():
        for i in range(12):
            n=tmp.stat().st_size if tmp.exists() else 0
            if n==size:
                break
            headers={'Range':f'bytes={n}-'} if n else {}
            try:
                with requests.get(url,stream=True,headers=headers,timeout=(20,75)) as r:
                    r.raise_for_status()
                    if n:
                        assert r.headers.get('Content-Range','').startswith(f'bytes {n}-')
                    with tmp.open('ab') as out:
                        for chunk in r.iter_content(2**20):
                            out.write(chunk)
                if tmp.stat().st_size==size:
                    break
            except requests.RequestException as exc:
                print(d,key,'retry',i+1,n,type(exc).__name__,flush=True)
                time.sleep(min(10,1+i))
        assert tmp.stat().st_size==size and shafile(tmp)==item['lfs']['oid'],key
        if f.exists():
            assert shafile(f)==item['lfs']['oid']
            tmp.unlink()
        else:
            tmp.replace(f)
    assert f.stat().st_size==size and shafile(f)==item['lfs']['oid']
    return f


def inputs(d):
    idx=obtain(d,INDEX)
    test=np.loadtxt(idx,dtype=int)
    assert len(test)==len(np.unique(test))
    print(d,'test indices',len(test),flush=True)
    return obtain(d,d+'_X.npy'),idx


PEER='822722cdd53f5bfb1e81fe51211bbb207e858852'
POSTFIX={'FordChallenge':'131723','Tiselac':'125831','USCActivity':'132318'}
BASE=f'https://raw.githubusercontent.com/urav06/research/{PEER}/experiments/results/benchmark_raw_data/'


def peer(d,truth,training):
    """Recompute the published fold-0 accuracy for each public per-row prediction."""
    # tsckit/data.py lines 64-96 in the frozen author repository use a
    # stratified bootstrap even at 100 percent. Rebuild it, not just its length.
    from sklearn.utils import resample
    def replicate(y):
        return resample(np.arange(len(y)),replace=True,n_samples=len(y),stratify=y,random_state=42)
    n=len(training)
    train_idx=replicate(training)
    test_idx=replicate(truth)
    data=f'benchmark_{d}_20251016_{POSTFIX[d]}.json'
    spec=get_file('refs25/peer/'+data,BASE+data)
    content=json.loads(spec.read_text(encoding='utf8'))
    assert content['total_runs']==content['successful_runs']==len(content['results'])==8
    rows=[]
    for i,item in enumerate(content['results']):
        assert item['dataset_name']==d and item['dataset_fold']==0
        assert item['n_train_samples']==n and item['n_test_samples']==len(truth)
        fname=item['predictions_file'].split('/')[-1]
        assert fname.endswith('.npy') and d in fname
        f=get_file(f'refs25/peer/{d}_{i}.npy',BASE+fname)
        pred=np.load(f,allow_pickle=False).ravel()
        assert pred.shape==truth.shape
        original_hits=int((pred==truth).sum())
        hits=int((pred==truth[test_idx]).sum())
        accuracy=hits/len(truth)
        rows.append(dict(dataset=d,method=item['algorithm_name'],train=n,test=len(truth),
             unique_train=len(np.unique(train_idx)),unique_test=len(np.unique(test_idx)),
             original_order_match=abs(original_hits/len(truth)-item['accuracy'])<1.e-9,
             published=100*item['accuracy'],hits=hits,measured=100*accuracy,
             verified=abs(accuracy-item['accuracy'])<1.e-9,
             result=BASE+data,predictions=BASE+fname,sha256=shafile(f)))
    return rows


def compare(names):
    """Use the raw, unprojected archive before any down-sampling or imputation."""
    from panel25 import file,fields,label
    from verify25 import all_locked
    all_locked()
    assert len(table('25/metrics'))==82
    checks,previous=[],[]
    for d in names:
        data,idx=inputs(d)
        labels=obtain(d,d+'_y.npy')
        x=np.load(data,mmap_mode='r',allow_pickle=False)
        y=np.load(labels,allow_pickle=False).reshape(-1)
        assert len(x)==len(y)
        te=np.loadtxt(idx,dtype=int)
        tr=np.setdiff1d(np.arange(len(x)),te)
        assert len(tr)+len(te)==len(x)
        # Derive a possible class-ID bijection from the training rows only.
        mapping={}
        ids={}
        for split,ix in [('TRAIN',tr),('TEST',te)]:
            exact=near=bad=0
            worst=0.
            n=0
            for n,row in enumerate(fields(file(d,split)),start=1):
                k=ix[n-1]
                a,b=row.rsplit(b':',1)
                assert len(a.split(b':'))==x.shape[1]
                v=np.fromstring(a.replace(b'?',b'nan').replace(b':',b','),sep=',',dtype=np.float32)
                expected=x[k].ravel()
                assert v.shape==expected.shape
                exact+=int(np.array_equal(v,expected,equal_nan=True))
                diff=abs(v.astype('f8')-expected)
                paired=np.isnan(v)&np.isnan(expected)
                near+=int((paired|(diff<=1.e-6+1.e-5*abs(expected))).all())
                worst=max(worst,float(np.max(np.where(paired,0.,np.nan_to_num(diff,nan=np.inf)))))
                a_id=label(b)
                b_id=y[k].item()
                if split=='TRAIN':
                    mapping.setdefault(a_id,b_id)
                    ids.setdefault(b_id,a_id)
                bad+=int(mapping.get(a_id)!=b_id or ids.get(b_id)!=a_id)
            assert n==len(ix)
            checks.append(dict(dataset=d,split=split,n=n,channels=x.shape[1],steps=x.shape[2],
                 float32_exact=exact,tolerance_match=near,max_abs=worst,label_mismatch=bad,
                 version=REVISIONS[d],sha256_x=shafile(data),sha256_y=shafile(labels),
                 sha256_indices=shafile(idx)))
            print(d,split,n,exact,near,worst,bad,flush=True)
        if d in POSTFIX:
            rows=peer(d,y[te],y[tr])
            previous.extend(rows)
            print('reproduced',d,sum(q['verified'] for q in rows),len(rows),flush=True)
        if len(names)==len(REVISIONS):
            save('25/monster_split',checks)
            if previous:
                save('25/peer_check',previous)


if __name__=='__main__':
    if sys.argv[1]=='compare':
        compare(sys.argv[2:] or list(REVISIONS))
    elif sys.argv[1]=='fetch':
        for dataset in sys.argv[2:] or REVISIONS:
            data,_=inputs(dataset)
            print(dataset,np.load(data,mmap_mode='r',allow_pickle=False).shape,flush=True)
