"""Reproducible discovery snapshot + bounded PDF triage. No paper text used as labels."""
import sys, csv, re, time, hashlib, tempfile, requests, argparse
from xml.etree import ElementTree as ET
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/cycle2'
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.gettempdir())
sys.path.insert(0, str(TMP / 'mrs2-pdf-lib'))
CACHE = TMP / 'mrs2-literature'
CACHE.mkdir(exist_ok=True)
SEEDS = ['2301.05785','2012.08791','2102.00457','2203.13652','1910.13051','1909.04939']
TOPICS = ['time series classification','activation function','activation functions','convolutional kernels',
          'time series representation','activation search','nonlinear activation','pooling operation',
          'dilated convolution','time series analysis']
def save(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read(name):
    with (OUT/name).open(encoding='utf8') as f: return list(csv.DictReader(f))

def discover():
    records={}
    for i,q in enumerate(TOPICS):
        file=CACHE/f'q{i}.xml'
        if not file.exists():
            time.sleep(3.2)
            url='https://export.arxiv.org/api/query?search_query=all:%22'+q.replace(' ','%20')+'%22&start=0&max_results=1000'
            r=requests.get(url,timeout=60)
            if r.status_code!=200:
                print('skip',q,r.status_code,flush=True)
                continue
            ET.fromstring(r.content)
            file.write_bytes(r.content)
        for row in ET.fromstring(file.read_bytes()).findall('{*}entry'):
            def field(k): return ' '.join(row.findtext('{*}'+k,'').split())
            arx=field('id').split('/abs/')[-1]
            key=re.sub(r'v\d+$','',arx)
            if not re.fullmatch(r'\d{4}\.\d{4,5}',key): continue
            title=field('title').lower()
            abstract=field('summary').lower()
            if any(s in title for s in ['cryptograph','cryptanalysis','encryption','elliptic curve','side-channel','attack','malware']):continue
            terms=['time series classification','activation function','minirocket','multirocket','random convolution','ucr','ablation','benchmark','resnet','cifar','pooling','dilation','relu','convolutional kernel','classification accuracy']
            rank=sum(2*(s in title)+(s in abstract) for s in terms)
            group='activation' if re.search('activation function|relu|nonlinear activation',title+' '+abstract) else 'signal'
            records.setdefault(key,dict(id=key,version=arx,topic=group,rank=rank,query=i))
        print(q,len(records),flush=True)
        if len(records)>=5000:break
    for id in SEEDS:records.setdefault(id,dict(id=id,version=id,topic='activation' if id==SEEDS[0] else 'signal',rank=-1,query=-1))
    rows=sorted(records.values(),key=lambda a:(-a['rank'],a['id']))
    save('index.csv',rows)
    pool={g:[a for a in rows if a['topic']==g and a['id'] not in SEEDS] for g in ['signal','activation']}
    selection=[records[k] for k in SEEDS]
    while len(selection)<500 and any(pool.values()):
        for ls in pool.values():
            if ls:selection.append(ls.pop(0))
    save('shortlist.csv',selection[:500])

def scan(limit):
    import pymupdf as pdf
    pdf.TOOLS.mupdf_display_errors(False)
    index='screen.csv'
    result=read(index) if (OUT/index).exists() else []
    seen={r['id'] for r in result}
    session=requests.Session()
    for paper in read('shortlist.csv'):
        if len([r for r in result if r['status']=='text'])>=limit:break
        k=paper['id']
        if k in seen: continue
        line=dict(id=k,status='',sha256='',pages=0,ablation=0,metric=0,table=0,code=0)
        start=time.monotonic()
        try:
            with session.get('https://arxiv.org/pdf/'+k,timeout=28,stream=True) as r:
                r.raise_for_status()
                buf=bytearray()
                for b in r.iter_content(131072):
                    buf.extend(b)
                    if len(buf)>24_000_000:raise ValueError('size')
                line['sha256']=hashlib.sha256(buf).hexdigest()
                with pdf.open(stream=buf,filetype='pdf') as doc:
                    line['pages']=len(doc)
                    pages=[p.get_text().lower() for p in doc]
                line['status']='text' if sum(map(len,pages))>500 else 'image'
                for tag,pattern in dict(ablation='ablation|sensitivity analysis|component analysis',metric='accuracy|error rate',table=r'table\s+[ivx\d]',code='github.com').items():
                    line[tag]=sum(bool(re.search(pattern,p)) for p in pages)
                if k in SEEDS:(CACHE/(k+'.pdf')).write_bytes(buf)
        except Exception as e:
            line['status']=str(getattr(getattr(e,'response',None),'status_code',type(e).__name__))
        result.append(line)
        save(index,result)
        if len(result)%10==0: print(len(result),line,flush=True)
        if line['status']=='429':break
        time.sleep(max(.1,3.1-(time.monotonic()-start)))

if __name__=='__main__':
    if 'discover' in sys.argv:discover()
    if 'scan' in sys.argv:scan(int(sys.argv[-1]))
