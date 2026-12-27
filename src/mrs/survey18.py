"""Supplementary literature audit only. Do not use paper maxima in the primary rankings."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import hashlib
import time
import requests
import pandas as pd
from sources import RES,CACHE,hashes
from tasks import save
from lock18 import verify

REVISION='adc21c11e42c32ab981f7edb2b0d45e1a38f812a'
REPO='aeon-toolkit/multiverse'
RAW='https://raw.githubusercontent.com/'+REPO+'/'+REVISION+'/'
FOLDER=CACHE/'paper-comparisons'
LIST=RES/'18/survey_files.csv'


def index():
    if LIST.exists():
        return pd.read_csv(LIST)
    u=f'https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1'
    r=requests.get(u,timeout=60)
    r.raise_for_status()
    tree=r.json()
    assert not tree['truncated'] and tree['sha']==REVISION
    rows=[]
    for t in tree['tree']:
        p=t['path']
        if p.startswith('published_results/') and p.endswith('.csv'):
            family=Path(p).parts[1]
            rows.append(dict(category=family,source=Path(p).stem,bytes=t['size'],
                             blob=t['sha'],url=RAW+quote(p)))
    assert len(rows)==118
    return save(rows,'18/survey_files')


def destination(s):
    f=FOLDER/(s.blob+'.csv')
    assert f.parent==FOLDER
    return f


def fetch(s):
    dest=destination(s)
    def valid(b):
        return (len(b)==s.bytes and
                hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==s.blob)
    if not dest.exists():
        for k in range(4):
            try:
                r=requests.get(s.url,timeout=45)
                r.raise_for_status()
                assert valid(r.content),s.url
                dest.write_bytes(r.content)
                break
            except requests.RequestException:
                if k==3:
                    raise
                time.sleep(7*(k+1))
    assert valid(dest.read_bytes())
    return dict(source=s.source,category=s.category,sha256=hashes(dest)[0])


def collect():
    verify()
    assert (RES/'18/test_comparison.csv').exists()
    FOLDER.mkdir(exist_ok=True)
    entries=index()
    with ThreadPoolExecutor(3) as e:
        rows=list(e.map(fetch,entries.itertuples(index=False)))
    save(rows,'18/survey_sha256')
    print('Checked',len(rows),'published literature files from Multiverse')


if __name__=='__main__':
    import sys
    if 'index' in sys.argv:
        print(index().groupby('category').size())
    else:
        collect()
