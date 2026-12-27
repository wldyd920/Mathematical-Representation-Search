"""Only the UCDHE multiclass Rowing folds. Keep array files outside version control."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
import pandas as pd
from tasks import CACHE,RES,save,hashes

D='UCDHE-Rowing-MC'
BASE='https://maxime-devanne.com/datasets/RehabPile/UCDHE_clf_mc/Rowing/'
REV='f7e4d81502a668bfc2c126105777f328b6259d8c'
P='adc21c11e42c32ab981f7edb2b0d45e1a38f812a'
RESULTS='https://raw.githubusercontent.com/MSD-IRIMAS/DeepRehabPile/'+REV+'/results/'
PATCH='https://raw.githubusercontent.com/aeon-toolkit/multiverse/'+P+'/multiverse/classification/'
PIN={'accuracy_ensemble.csv':'bf645cf34d0eaa056b96078b186b7ecc58d43348195ac4a4c4f690489e71e53c',
     'balanced_accuracy_ensemble.csv':'f03272c1795ec8dfde7a7bc1958f7f304aeec5e5dfd71e1be2212c28001d0edf',
     '_patchmtsc.py':'6e5c8b60ef5e781b4826e65f66544af37ba7f2de93708f3c17582e29a2b67ef5',
     '_torch_base.py':'9f8e5be986abfe22895fc9f408a7112cc12c0c53a7fbeda13cb5d1964ebb0325'}
DIR=CACHE/'rehab-18'
LIST=RES/'18/rehab_files.csv'


def address(f,part,field):
    assert part in ('train','test') and field in ('s','x','y','subjects') and f in range(5)
    key=part+'_subjects' if field=='subjects' else field+'_'+part
    return 'fold'+str(f)+'/'+key+'_fold'+str(f)+'.npy'


def files():
    a={address(f,subset,name):BASE+address(f,subset,name) for f in range(5)
       for subset in ['train','test'] for name in ['subjects','s','y','x']}
    a['info.json']=BASE+'info.json'
    for k in PIN:
        a[k]=(RESULTS if k.endswith('.csv') else PATCH)+k
    return a


def fetch(k):
    url=files()[k]
    target=DIR/k
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        for j in range(4):
            try:
                r=requests.get(url,timeout=(15,120))
                r.raise_for_status()
                if k.endswith('.npy'):
                    assert r.content.startswith(b'\x93NUMPY')
                elif k=='info.json':
                    assert r.json()['nb_classes']==5
                else:
                    assert hashlib.sha256(r.content).hexdigest()==PIN[k]
                tmp=target.with_suffix('.part')
                tmp.write_bytes(r.content)
                tmp.replace(target)
                break
            except (requests.RequestException,AssertionError):
                if j==3:
                    raise
                time.sleep(6*(j+1))
    h=hashes(target)[0]
    if k in PIN:
        assert PIN[k]==h
    return dict(key=k,url=url,bytes=target.stat().st_size,sha256=h)


def audit():
    if not LIST.exists():
        raise RuntimeError('Run rehab_files18.py first to retain version hashes.')
    q=pd.read_csv(LIST).set_index('key')
    assert len(q)==45 and set(q.index)==set(files())
    for k in files():
        assert files()[k]==q.loc[k,'url'] and hashes(DIR/k)[0]==q.loc[k,'sha256']
        if k in PIN:
            assert q.loc[k,'sha256']==PIN[k]


def load(f,part,key):
    return np.load(DIR/address(f,part,key),allow_pickle=False)


def acquire():
    with ThreadPoolExecutor(2) as pool:
        values=[]
        for row in pool.map(fetch,files()):
            print(row['key'],row['bytes'],flush=True)
            values.append(row)
    if not LIST.exists():
        save(values,'18/rehab_files')
    audit()
    print('Verified',len(values),'source files')


if __name__=='__main__':
    acquire()
