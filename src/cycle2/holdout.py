"""File acquisition only. Do not consult paper scores in this step."""
from bank import OUT,CACHE,save,requests,json,hashlib,pd
from concurrent.futures import ThreadPoolExecutor
import time
TEST=CACHE.parent/'mrs2-independent'
TEST.mkdir(exist_ok=True)
TASKS=dict(Haptics=11197538,InlineSkate=11197575,InsectWingbeatSound=11197635,Mallat=11197731,
 MedicalImages=11197752,SemgHandMovementCh2=11198197,ShapeletSim=11198235,SwedishLeaf=11198315,
 TwoPatterns=11198356,UWaveGestureLibraryX=11198374,Wine=11198391,Worms=11198402)
def download(row):
    file=row['file']
    p=TEST/file
    if not p.exists():
        for k in range(3):
            try:
                r=requests.get(row['url'],timeout=60)
                r.raise_for_status()
                data=r.content
                assert hashlib.md5(data).hexdigest()==row['md5']
                p.write_bytes(data)
                break
            except (requests.RequestException,AssertionError):
                if k==2:raise
                time.sleep(3+3*k)
    data=p.read_bytes()
    assert hashlib.md5(data).hexdigest()==row['md5']
    row['sha256']=hashlib.sha256(data).hexdigest()
    print(file,len(data),flush=True)
    return row
if __name__=='__main__':
    path=OUT/'held_files.csv'
    if path.exists():rows=pd.read_csv(path).to_dict('records')
    else:
        url='https://raw.githubusercontent.com/time-series-machine-learning/tsml-repo/main/manifest/zenodo_files.jsonl'
        r=requests.get(url,timeout=60)
        r.raise_for_status()
        items={(t['record_id'],t['key']):t['checksum'] for t in map(json.loads,r.text.splitlines())}
        rows=[]
        for d,id in TASKS.items():
            for part in ('TRAIN','TEST'):
                name=d+'_'+part+'.ts'
                rows.append(dict(file=name,url=f'https://zenodo.org/records/{id}/files/{name}',md5=items[id,name].split(':')[1]))
    with ThreadPoolExecutor(2) as p:result=list(p.map(download,[x.copy() for x in rows]))
    if path.exists():assert rows==result
    else:save(result,'held_files')
