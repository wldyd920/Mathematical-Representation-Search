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
    tmp=f.with_suffix('.part')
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
        tmp.replace(f)
    assert f.stat().st_size==size and shafile(f)==item['lfs']['oid']
    return f


def inputs(d):
    idx=obtain(d,INDEX)
    test=np.loadtxt(idx,dtype=int)
    assert len(test)==len(np.unique(test))
    print(d,'test indices',len(test),flush=True)
    return obtain(d,d+'_X.npy'),idx


if __name__=='__main__':
    if sys.argv[1]=='fetch':
        for dataset in sys.argv[2:] or REVISIONS:
            data,_=inputs(dataset)
            print(dataset,np.load(data,mmap_mode='r',allow_pickle=False).shape,flush=True)
