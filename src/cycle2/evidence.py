"""Audited table adapters. Keep only derived comparisons and provenance."""
from literature import CACHE, OUT, read, save, requests, hashlib, re
import pymupdf
import numpy as np

HASH={'2409.01115':'85f5ac980b42c774fba796c45a1054bd35d4abc776292d62e037c9cb3bc0f55d',
      '2412.20269':'9b58b714733d06318cd8b98ef67457b7fa5940c80f29153e2263fe36f4bf51f1',
      '2109.14545':'003b0e60bd9d0eb15c868d3f2797d4790d71c31812f1384e004bd6066c6ba1ff'}
def page(k,num):
    p=CACHE/(k+'.pdf')
    if not p.exists():
        r=requests.get('https://arxiv.org/pdf/'+k,timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==HASH[k]
    with pymupdf.open(p) as doc:return doc[num-1].get_text().splitlines()

def act_table(k,num,table,rows,n,skip):
    a=page(k,num)
    i=next(i for i,l in enumerate(a) if l.startswith('Table '+str(table)+':'))+skip
    data={}
    for j in range(rows):
        idx=i+(n+1)*j
        vals=a[idx+1:idx+n+1]
        if table==10:
            scores=[sum(int(t)*u for t,u in zip(v.split(':'),[3600,60,1])) for v in vals]
        else:
            assert all('±' in v for v in vals)
            scores=[float(v.split('±')[0]) for v in vals]
            assert all(0<=v<=100 for v in scores)
        data[a[idx].split()[0]]=scores
    assert len(data)==rows and 'ReLU' in data
    return a[i-n:i],data

def main():
    rows=[]
    def put(k,table,d,ctx,change,left,right,pp,dt=''):
        rows.append(dict(paper=k,table=table,dataset=d,setting=ctx,change=change,
                         before=left,after=right,delta_pp=round(pp,5),delta_seconds=dt))
    k='2409.01115'
    a=page(k,6)
    assert a[2:17]==['PPV','ZC','MPV','MIPV','LSPV']*3 and a[17:27]==['DIFF']*5+['MIX']*5
    assert a[-1]=='6'
    body=np.array(a[27:-1]).reshape(-1,16)
    assert len(body)==len(set(body[:,0]))==34 and body[-1,0]=='FiftyWords'
    tags=[v+'_'+p for v in ['raw','diff','mix'] for p in a[2:7]]
    for name,*cells in body:
        x=np.array(cells,dtype=float)
        assert x.min()>=0 and x.max()<=100
        for j in range(1,15):
            b=j-j%5 if j%5 else 0
            kind='pool' if j%5 else ('input' if j==5 else 'input+width')
            put(k,1,name,'modified MiniRocket / mean 30 splits',kind,tags[b],tags[j],x[j]-x[b])
    k='2109.14545'
    cols,times=act_table(k,14,10,18,6,10)
    for t,d in [(8,'CIFAR10'),(9,'CIFAR100')]:
        names,vals=act_table(k,t+4,t,18,6,10)
        assert names==cols and list(vals)==list(times)
        for j,net in enumerate(names):
            for name,vec in vals.items():
                if name!='ReLU':
                    dt=times[name][j]-times['ReLU'][j] if t==9 else ''
                    put(k,t,d,net+' / Adam 100 epochs 5 trials','activation','ReLU',name,vec[j]-vals['ReLU'][j],dt)
    k='2412.20269'
    opts,vals=act_table(k,48,23,8,4,8)
    assert opts==['SGD','Momentum','AdamW','RMSprop']
    for j,opt in enumerate(opts):
        for name,vec in vals.items():
            if name!='ReLU':
                put(k,23,'CIFAR10','SqueezeNext / '+opt+' 200 epochs >=5 trials','activation','ReLU',name,vec[j]-vals['ReLU'][j])
    assert len(rows)==len(set(tuple(list(r.values())[:7]) for r in rows))==708
    assert rows[0]['delta_pp']==-.9 and rows[13]['delta_pp']==3.57
    assert next(r for r in rows if r['after']=='TeLU')['delta_pp']==-.44
    save('effects.csv',rows)
    save('papers.csv',[dict(paper=k,pdf='https://arxiv.org/pdf/'+k,sha256=h) for k,h in HASH.items()])
    print(len(rows),sum(r['delta_pp']<0 for r in rows),sum(r['delta_pp']==0 for r in rows))
if __name__=='__main__':main()
