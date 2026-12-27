"""Data release audit. Default uses manifests only and never parses outcomes."""
import ast
import hashlib
import json
import sys
import requests
import numpy as np
import pandas as pd
from tasks import CACHE,RES,save,lines,hashes
from sources import catalogue
from folds18 import UCR,UEA,local

AEON='b694b1c03c0a753cc844dcb9ee357d77ca6bda6b'
BASE='https://raw.githubusercontent.com/aeon-toolkit/aeon/'+AEON+'/aeon/datasets/'
PIN={'tsc_datasets.py':'5d08ac360afd515a57acd7ebb5ba5ab660325e2f3888dd4cdeeae02e8ad29a85',
     '_data_loaders.py':'0101bc3c830e76b5f6d4f0d78dcf48ab47b8f5ac881abeed0c84c1048e2cfb2a'}
FOLDER=CACHE/'data-audit'
FOLDER.mkdir(exist_ok=True)


def source(name):
    dest=FOLDER/name
    if not dest.exists():
        r=requests.get(BASE+name,timeout=45)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==PIN[name]
        dest.write_bytes(r.content)
    assert hashes(dest)[0]==PIN[name]
    return dest.read_text(encoding='utf8')


def manifest():
    catalogue()
    return {(row['record_id'],row['key']):row for row in
            map(json.loads,(CACHE/'zenodo-files.jsonl').read_text(encoding='utf8').splitlines())}


def check():
    data=manifest()
    t=ast.parse(source('tsc_datasets.py'))
    catalog=ast.literal_eval(next(node.value for node in t.body if isinstance(node,ast.Assign)
                                  and node.targets[0].id=='tsc_zenodo'))
    assert 'if load_equal_length and eq_present:' in source('_data_loaders.py')
    rows=[]
    for tag in ['sealed','oracle']:
        table=pd.read_csv(RES/(tag+'_files.csv'))
        for r in table.itertuples():
            d,split=r.file[:-3].rsplit('_',1)
            name=local(d)
            a=data[r.record,r.file]
            assert a['size']==r.bytes and a['checksum']=='md5:'+r.md5
            old=catalog.get(name)
            v=data.get((old,r.file),{})
            task=name
            for suffix in ('_eq','_nmv'):
                if all((old,name+suffix+'_'+s+'.ts') in data for s in ('TRAIN','TEST')):
                    task+=suffix
            rows.append(dict(dataset=d,pool=tag,split=split,file=r.file,local_record=r.record,
                  aeon_160_record=old,matching_record=r.record==old,name=name,
                  default_variant=(name==d),equal_complete_variant=task,
                  variant_matches=d==task,verified_metadata=v.get('checksum')==a['checksum'],
                  bytes_local=r.bytes,bytes_aeon=v.get('size'),profile='TIGER' if d in UCR else
                  'TS-ICL-UEA' if d in UEA else 'release-only'))
    a=save(rows,'18/version_check')
    b=a[a.split=='TRAIN']
    print(b.groupby('pool').matching_record.agg(['sum','size']))
    print(a[~a.verified_metadata][['file','bytes_local','bytes_aeon']])
    print('equal+complete settings',b[b.profile=='TIGER'].variant_matches.sum(),'of',len(UCR))


def obtain(row):
    import time
    key=row['key']
    dst=FOLDER/(str(row['record_id'])+'-'+key)
    assert dst.parent==FOLDER
    if not dst.exists():
        for i in range(5):
            try:
                urls=[f"https://zenodo.org/records/{row['record_id']}/files/{key}?download=1",
                      row['download_url']]
                with requests.get(urls[i%2],stream=True,timeout=(15,150)) as response:
                    response.raise_for_status()
                    part=dst.with_suffix('.part')
                    with part.open('wb') as f:
                        for data in response.iter_content(262144):
                            f.write(data)
                if part.stat().st_size!=row['size'] or hashes(part)[1]!=row['checksum'][4:]:
                    raise ValueError('archive mismatch')
                part.replace(dst)
                break
            except (requests.RequestException,ValueError):
                if i==4:
                    raise
                time.sleep(10*(1+i))
    assert hashes(dst)[1]==row['checksum'][4:]
    return dst


def numeric(path):
    a=[];t=[]
    for series,y in lines(path):
        x=np.array([np.fromstring(col.replace('?','nan'),sep=',') for col in series.split(':')])
        a.append(x)
        t.append(y.lower().strip())
    return np.stack(a),np.asarray(t)


def compare_versions():
    # Reserved for after publishing the official prediction lock and attaching outcomes.
    from lock18 import verify
    verify()
    assert (RES/'18/test_comparison.csv').exists()
    checks=pd.read_csv(RES/'18/version_check.csv')
    source=manifest()
    out=[]
    for r in checks[~checks.verified_metadata].itertuples():
        row=source[r.aeon_160_record,r.file]
        p=obtain(row)
        x,t=numeric(CACHE/r.file)
        b,z=numeric(p)
        same=x.shape==b.shape
        info=dict(dataset=r.dataset,part=r.split,document=r.file,release=r.aeon_160_record,
                  url=row['download_url'],sha256=hashes(p)[0],local_shape=str(x.shape),
                  reference_shape=str(b.shape),same_shape=same,same_labels=np.array_equal(t,z))
        if same:
            valid=np.isfinite(x)&np.isfinite(b)
            aligned=np.isclose(x,b,rtol=0,atol=0,equal_nan=True)
            info.update(equal_rows=int(aligned.all(axis=(1,2)).sum()),
                      exact=float(aligned.mean()),near=float(np.isclose(x,b,rtol=1e-6,atol=1e-7,equal_nan=True).mean()),
                      max_difference=float(abs(x[valid]-b[valid]).max()),different_labels=int((t!=z).sum()))
        out.append(info)
    a=save(out,'18/version_comparison','%.14g')
    print(a.drop(columns=['url','sha256']).to_string(index=False))


if __name__=='__main__':
    if 'values' in sys.argv:
        compare_versions()
    else:
        check()
