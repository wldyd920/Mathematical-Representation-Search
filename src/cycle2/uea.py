from holdout import TEST,download,ThreadPoolExecutor,requests,json,OUT,pd,save
IDS=dict(ArticularyWordRecognition=11204924,AtrialFibrillation=11206175,BasicMotions=11206179,
 Epilepsy=11206204,ERing=11206210,EthanolConcentration=11206212,FingerMovements=11206220,
 HandMovementDirection=11206224,Handwriting=11206227,Libras=11206239,NATOPS=11206248,RacketSports=11206263)
if __name__=='__main__':
    path=OUT/'uea_files.csv'
    if path.exists():rows=pd.read_csv(path).to_dict('records')
    else:
        url='https://raw.githubusercontent.com/time-series-machine-learning/tsml-repo/main/manifest/zenodo_files.jsonl'
        r=requests.get(url,timeout=65)
        r.raise_for_status()
        items={(t['record_id'],t['key']):t['checksum'] for t in map(json.loads,r.text.splitlines())}
        rows=[]
        for d,id in IDS.items():
            for part in ('TRAIN','TEST'):
                name=d+'_'+part+'.ts'
                rows.append(dict(file=name,url=f'https://zenodo.org/records/{id}/files/{name}',md5=items[id,name].split(':')[1]))
    with ThreadPoolExecutor(2) as p: result=list(p.map(download,[x.copy() for x in rows]))
    if path.exists():assert rows==result
    else:save(result,'uea_files')
