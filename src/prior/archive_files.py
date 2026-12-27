"""Ensure the 48 older UCR pairs required for rerunning development are complete."""
from inputs import ROOT,pd,hashlib,requests,ThreadPoolExecutor
from bank import CACHE,manifests

def fetch_pair_file(row):
    dst=CACHE/row.file
    if not dst.exists():
        r=requests.get(row.url,timeout=120)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==row.sha256
        dst.write_bytes(r.content)
    assert hashlib.sha256(dst.read_bytes()).hexdigest()==row.sha256

if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    wanted={key for f in manifests().file for key in [f,f.replace('_TRAIN.ts','_TEST.ts')]}
    frame=pd.concat([pd.read_csv(ROOT/('results/'+k+'.csv')) for k in
                    ('phase03/sources','phase03/extra_sources','phase11/sources','phase11b/sources')])
    rows=frame[frame.file.isin(wanted)].drop_duplicates('file')
    assert len(rows)==len(wanted)==96
    with ThreadPoolExecutor(2) as pool:list(pool.map(fetch_pair_file,rows.itertuples()))
    print(len(rows),'archived partitions verified')
