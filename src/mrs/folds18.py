"""Provenance for the exact 8 x 30 supplied training-index lists. Contains no labels."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
import pandas as pd
from sources import CACHE,RES,hashes

VERSION='1a48aacfdade93fa6b30b90d6f3a40b0dd1762c8'
ROOT=CACHE/'tiger-indices'
ROOT.mkdir(exist_ok=True)
LIST=RES/'18/fold_files.csv'
UCR=('HandOutlines','MixedShapesRegularTrain','Colposcopy','Covid3Month_disc',
     'KeplerLightCurves','MelbournePedestrian_nmv','PLAID_eq','Tools')
UEA=('DuckDuckGeese','EigenWorms','FaceDetection','MotorImagery','PEMS-SF','PenDigits')


def path(d,i):
    if d not in UCR or i not in range(30):
        raise ValueError((d,i))
    return ROOT/f'{d}-{i:02}.txt'


def local(d):
    return d.removesuffix('_nmv').removesuffix('_eq')


def get(entry):
    d,i,tree=entry
    name=f'PythonResampleIndices/{local(d)}/resample{i}Indices_TRAIN.txt'
    url=f'https://raw.githubusercontent.com/johannfaouzi/TIGER/{VERSION}/{name}'
    destination=path(d,i)
    if not destination.exists():
        for k in range(5):
            try:
                r=requests.get(url,timeout=55)
                r.raise_for_status()
                payload=r.content
                assert len(payload)==tree[name]['size']
                assert hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()==tree[name]['sha']
                destination.write_bytes(payload)
                break
            except requests.RequestException:
                if k==4:
                    raise
                time.sleep(5*(k+1))
    data=destination.read_bytes()
    assert len(data)==tree[name]['size']
    assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==tree[name]['sha']
    return dict(dataset=d,reference=local(d),resample=i,file=destination.name,url=url,
               blob=tree[name]['sha'],sha256=hashes(destination)[0])


def fetch():
    if LIST.exists() and all(path(d,i).exists() for d in UCR for i in range(30)):
        validate()
        return
    u=f'https://api.github.com/repos/johannfaouzi/TIGER/git/trees/{VERSION}?recursive=1'
    r=requests.get(u,timeout=120)
    r.raise_for_status()
    meta=r.json()
    assert meta['sha']==VERSION and not meta['truncated']
    tree={v['path']:v for v in meta['tree']}
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for row in pool.map(get,[(d,i,tree) for d in UCR for i in range(30)]):
            rows.append(row)
            if len(rows)%30==0:
                print(row['dataset'],len(rows),'downloaded and hashed',flush=True)
    LIST.parent.mkdir(exist_ok=True,parents=True)
    if not LIST.exists():
        pd.DataFrame(rows).to_csv(LIST,index=False,lineterminator='\n')
    validate()


def validate():
    data=pd.read_csv(LIST)
    assert set(zip(data.dataset,data['resample']))=={(d,k) for d in UCR for k in range(30)} and len(data)==240
    for r in data.itertuples():
        assert hashes(path(r.dataset,r.resample))[0]==r.sha256


if __name__=='__main__':
    fetch()
