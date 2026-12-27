"""Retrieve TSML archives and validate inputs using the public manifest."""
from pathlib import Path
import os,sys,hashlib,tempfile,time,json
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/11d-h'
OUT.mkdir(exist_ok=True,parents=True)
CACHE=Path(tempfile.gettempdir())/'mrs-de'
CACHE.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'src/cycle2'))
from multi import IDS,load
G=dict(SelfRegulationSCP1=11206265,SelfRegulationSCP2=11206269,StandWalkJump=11206278,
       Blink=18735667,EyesOpenShut=18496872,AppliancesEnergy_disc=18497240,AutomotiveRoadTrials=18497336,
       AsphaltObstaclesCoordinates_eq=18497270,**{'UIPRMD-DS-C':18511325,'SPHERE-WUS':18510936,
       'KINECAL-GGFV':18510901},BoneProbAgeGroup=18498595)
H=dict(Cricket=11206185,UWaveGestureLibrary=11206282,JapaneseVowels_eq=18735628,CharacterTrajectories_eq=18723007)
U=dict(ACSF1=11184893,FiftyWords=11191097,Phoneme=11197891,PigAirwayPressure=11197911)
T=dict(ButtonPress=15522930,Heartbeat=11206229)
URL='https://raw.githubusercontent.com/time-series-machine-learning/tsml-repo/main/manifest/zenodo_files.jsonl'
def save(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.11g',lineterminator='\n')
def download(item):
    fname,id,md5=item
    p=CACHE/fname
    for retry in range(4):
        try:
            if not p.exists():
                url=f'https://zenodo.org/records/{id}/files/{fname}' if not retry%2 else f'https://zenodo.org/api/records/{id}/files/{fname}/content'
                r=requests.get(url,timeout=100)
                r.raise_for_status()
                if hashlib.md5(r.content).hexdigest()!=md5:raise ValueError('manifest mismatch')
                p.write_bytes(r.content)
            assert hashlib.md5(p.read_bytes()).hexdigest()==md5
            break
        except (ValueError,requests.RequestException) as e:
            if retry==3:
                print('blocked',fname,str(e)[:100],flush=True)
                return None
            time.sleep(3*(retry+1))
    print('ok',fname,flush=True)
    return dict(file=fname,record=id,md5=md5,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def prepare(tasks,tag):
    out=OUT/(tag+'_sources.csv')
    ref=None
    if out.exists():
        ref=pd.read_csv(out,dtype={'md5':str}).to_dict('records')
        ref=[r for r in ref if r['file'].rsplit('_',1)[0] in tasks]
        assert len(ref)==len(tasks)*2
        items=[(r['file'],r['record'],r['md5']) for r in ref]
    else:
        r=requests.get(URL,timeout=60);r.raise_for_status()
        mf={(d['record_id'],d['key']):d['checksum'].split(':')[1] for d in map(json.loads,r.text.splitlines())}
        items=[]
        for name,id in tasks.items():
            for part in ['TRAIN','TEST']:
                file=f'{name}_{part}.ts'
                items.append((file,id,mf[id,file]))
    with ThreadPoolExecutor(2) as pool: data=list(pool.map(download,items))
    assert all(data) and len(data)==len(tasks)*2
    if ref is not None:
        assert ref==data
    elif out.exists():
        assert pd.read_csv(out,dtype={'md5':str}).to_dict('records')==data
    else:
        save(data,tag+'_sources')
def read(name,part,tag):
    if tag=='dev':return load(name,part)
    src=CACHE/(name+'_'+part+'.ts')
    df=pd.read_csv(OUT/(tag+'_sources.csv')).set_index('file')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==df.loc[src.name,'sha256']
    lines=src.read_text(encoding='latin1').lower().split('@data')[-1].strip().splitlines()
    rows=[line.strip().split(':') for line in lines if line.strip() and not line.startswith('#')]
    x=np.stack([np.stack([np.fromstring(s.replace('?','nan'),sep=',') for s in row[:-1]]) for row in rows])
    return x,np.array([row[-1].strip() for row in rows])
if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='eye':
            if not (OUT/'g_sources.csv').exists():raise FileNotFoundError('Run dataio.py g first')
            prepare({'EyesOpenShut':G['EyesOpenShut']},'g')
            continue
        prepare({'g':G,'h':H,'u':U,'transfer':T}[key],key)
