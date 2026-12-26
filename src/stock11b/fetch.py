"""Download public historical data only. Keep raw prices in the local cache."""
import csv,hashlib,os,tempfile,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/stock11b'
CACHE=Path(tempfile.gettempdir())/'mrs11b-stocks-v1'
REV='330708b5ddc359961078bef469f43f48992fd6e4'
SP='https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2017-01-01&coed=2025-12-31'
def get(url):
    for i in range(3):
        try:
            r=requests.get(url,timeout=40)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i==2:raise
            time.sleep(i+2)
def download(row):
    fn,url,expected=row
    path=CACHE/fn
    if not path.exists():
        if fn=='dow.zip':
            original=CACHE.parent/'mrs-public-phase03-v1'/fn
            data=original.read_bytes() if original.exists() else get(url)
        else:data=get(url)
        if fn.endswith('.csv'):assert b'Date,Open' in data[:60] or b'observation_date,SP500' in data[:60]
        if expected:assert hashlib.sha256(data).hexdigest()==expected,fn
        path.write_bytes(data)
    data=path.read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    if expected:assert expected==sha,fn
    return dict(file=fn,url=url,sha256=sha)
def inventory():
    with (OUT/'sources.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    CACHE.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True,parents=True)
    frozen=(OUT/'sources.csv').exists()
    if frozen:
        rows=[(r['file'],r['url'],r['sha256']) for r in inventory()]
    else:
        url=f'https://api.github.com/repos/yumoxu/stocknet-dataset/contents/price/raw?ref={REV}'
        r=requests.get(url,timeout=40);r.raise_for_status()
        files=sorted([v['name'] for v in r.json() if v['name'].endswith('.csv')])
        print('Raw equities:',len(files),files[:5],flush=True)
        assert 'AAPL.csv' in files and len(files)==len(set(files))
        rows=[(name,f'https://raw.githubusercontent.com/yumoxu/stocknet-dataset/{REV}/price/raw/{name}',None) for name in files]
        with (ROOT/'results/phase11/sources.csv').open() as f:
            dow=next(d for d in csv.DictReader(f) if d['file']=='dow.zip')
        rows.extend([('sp500.csv',SP,None),('dow.zip',dow['url'],dow['sha256'])])
    with ThreadPoolExecutor(3) as pool:
        result=list(pool.map(download,rows))
    if frozen:assert result==inventory()
    else:
        with (OUT/'sources.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,result[0],lineterminator='\n')
            writer.writeheader();writer.writerows(result)
    print('Verified',len(result),'files')
if __name__=='__main__':main()
