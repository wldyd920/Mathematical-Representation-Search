"""Inputs and fixed splits. Only hashes and scores are shipped."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/series'))
from dataio import G,H,U,T,CACHE,IDS,read,download,URL,np,pd,hashlib,json,requests,ThreadPoolExecutor,time
from operators import labels
sys.path.insert(0,str(ROOT/'src/series'))
OUT=ROOT/'results/11i-k'
OUT.mkdir(parents=True,exist_ok=True)
MTS={'IRDS-EFL':18510498,'IRDS-STL':18510520,'KIMORE-Sq-C':18510889,'KINECAL-3WFV':18510895,
     'UIPRMD-HS-C':18511341,'UIPRMD-SASLR-C':18511347,'UIPRMD-STS-C':18511363,
     'BoneIntensitiesAgeGroup':18498586,'BeijingPM10Quality_disc_nmv':18497561,
     'AsphaltRegularityCoordinates_eq':18497298}
UNI=dict(BirdChicken=11185259,CinCECGTorso=11186247,Computers=11186293,
         DistalPhalanxOutlineAgeGroup=11186386,EOGHorizontalSignal=11190930,Fungi=11191230,
         Lightning2=11197697,RefrigerationDevices=11197996,ToeSegmentation2=11198342,WordSynonyms=11198396)
TASKS={**MTS,**UNI}
LM={'IRDS-SAR':18510507,'IRDS-STR':18510522,'UIPRMD-IL-C':18511343,
    'UIPRMD-SSA-C':18511351,'UIPRMD-SSS-C':18511361,'AsphaltPavementTypeCoordinates_eq':18497280}
LU=dict(ScreenType=11198182,EOGVerticalSignal=11190951,WormsTwoClass=11198406,
        FaceAll=11191011,PigCVP=11197924,MiddlePhalanxTW=11197799)
L={**LM,**LU}
def save(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')

def prepare(tasks=TASKS,stem='sources'):
    out=OUT/(stem+'.csv')
    if out.exists():
        rows=pd.read_csv(out,dtype={'md5':str}).to_dict('records')
        items=[(r['file'],r['record'],r['md5']) for r in rows]
    else:
        m=requests.get(URL,timeout=75);m.raise_for_status()
        ref={(v['record_id'],v['key']):v['checksum'].split(':')[-1] for v in map(json.loads,m.text.splitlines())}
        items=[]
        for d,idx in tasks.items():
            for part in ['TRAIN','TEST']:
                f=d+'_'+part+'.ts'
                items.append((f,idx,ref[idx,f]))
    with ThreadPoolExecutor(4) as pool:info=list(pool.map(download,items))
    assert all(info) and len(info)==2*len(tasks)
    if out.exists():assert rows==info
    else:save(info,stem)

if __name__=='__main__':
    if 'extra' in sys.argv[1:]:prepare(L,'l_sources')
    else:prepare()
