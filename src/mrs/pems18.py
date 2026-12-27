"""Match PEMS-SF with the UCI distribution after the prediction lock, without model fitting."""
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from tasks import CACHE,save,_path,lines,hashes
from lock18 import verify
from score18 import rd
from duplicate18 import fingerprint

LINK='https://archive.ics.uci.edu/static/public/204/pems+sf.zip'
DEST=CACHE/'data-audit/uci-pems-sf.zip'
D='PEMS-SF'


def download():
    DEST.parent.mkdir(exist_ok=True,parents=True)
    if not DEST.exists():
        for attempt in range(4):
            try:
                part=DEST.with_suffix('.part')
                with requests.get(LINK,stream=True,timeout=(20,100)) as r:
                    r.raise_for_status()
                    with part.open('wb') as f:
                        for chunk in r.iter_content(524288):
                            f.write(chunk)
                with zipfile.ZipFile(part) as z:
                    assert z.testzip() is None
                part.replace(DEST)
                break
            except (requests.RequestException,zipfile.BadZipFile):
                if attempt==3:
                    raise
                time.sleep(5*(attempt+1))


def matrix(row):
    v=np.fromstring(row.strip().strip(b'[]').replace(b';',b' '),sep=' ')
    assert v.shape==(963*144,)
    return v.reshape(963,144)


def flat(row):
    return np.fromstring(row.strip().strip(b'[]'),sep=' ')


def origin():
    verify()
    identity=rd('identity').set_index('dataset').loc[D]
    assert identity.channels==963 and identity.used_channels==24
    download()
    digest=hashes(DEST)[0]
    summary=[];details=[]
    selected=np.linspace(0,962,24,dtype=int)
    with zipfile.ZipFile(DEST) as z:
        keys={Path(k).name.lower():k for k in z.namelist()}
        ids=flat(z.read(keys['randperm'])).astype(int)
        assert np.array_equal(np.sort(ids),np.arange(1,441))
        offset=0
        seen={};projected={}
        for part in ['TRAIN','TEST']:
            key='pems_'+part.lower()
            labels=flat(z.read(keys[key+'labels']))
            src=_path('sealed',D,part)
            data=lines(src)
            rows=[]
            with z.open(keys[key]) as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    j=len(rows)
                    orig=matrix(line)
                    series,truth=next(data)
                    current=np.fromstring(series.replace(':',','),sep=',').reshape(963,144)
                    assert np.isfinite(current).all() and np.isfinite(orig).all()
                    a=fingerprint(orig)
                    b=fingerprint(current)
                    h=fingerprint(np.round(current[selected],7))
                    if part=='TRAIN':
                        seen.setdefault(a,[]).append(j)
                        projected.setdefault(h,[]).append(j)
                    report=dict(dataset=D,split=part,case=j,permutation_entry=ids[offset+j],
                           same_row=a==b,abs_max=float(np.max(np.abs(current-orig))),
                           same_label=bool(labels[j]==float(truth)),
                           other_source_row=int(a in seen and part=='TEST'),
                           other_projected_row=int(h in projected and part=='TEST'),
                           source_nonzero=int(np.count_nonzero(np.any(orig!=0,axis=1))),
                           selected_nonzero=int(np.count_nonzero(np.any(current[selected]!=0,axis=1))),
                           unique_values=int(np.unique(current[selected]).size))
                    rows.append(report)
            assert len(rows)==len(labels) and next(data,None) is None
            offset+=len(rows)
            t=pd.DataFrame(rows)
            details.extend(rows)
            summary.append(dict(dataset=D,partition=part,n=len(t),url=LINK,source_sha256=digest,
                      archive_sha256=hashes(src)[0],same_row=int(t.same_row.sum()),
                      same_label=int(t.same_label.sum()),max_difference=t.abs_max.max(),
                      source_matches=t.other_source_row.sum(),projected_matches=t.other_projected_row.sum(),
                      zero_all=int((t.source_nonzero==0).sum()),zero_selected=int((t.selected_nonzero==0).sum()),
                      constant_selected=int((t.unique_values==1).sum())))
    assert offset==440
    a=save(summary,'18/pems_source','%.14g')
    b=save(details,'18/pems_identity','%.14g')
    test=b[b.split=='TEST']
    assert test.other_projected_row.sum()==identity.rounded_input
    print(a.drop(columns=['url','source_sha256','archive_sha256']).to_string(index=False))
    print(test.groupby('other_projected_row')[['source_nonzero','selected_nonzero','unique_values']].median())


if __name__=='__main__':
    origin()
