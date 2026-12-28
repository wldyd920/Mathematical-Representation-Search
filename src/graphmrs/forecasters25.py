"""Check additional MONSTER fold-0 tables separately by training budget and seed."""
from shared import get_file,np,pd,save,shafile,table
import json
import hashlib

REV='7f036d48e112a062350584606fab2fd86c869ffb'
REPO='Rachet2006/frozen-forecasters-monster'


def run():
    meta=get_file('frozen-peer.json',f'https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1')
    listing=json.loads(meta.read_text(encoding='utf8'))
    assert listing['sha']==REV and not listing['truncated']
    checks=table('25/monster_split')
    counts=checks.pivot(index='dataset',columns='split',values='n')
    rows=[]
    files=[]
    for obj in listing['tree']:
        path=obj['path']
        if not (path.startswith('results/runs') and path.endswith('.csv')):
            continue
        url=f'https://raw.githubusercontent.com/{REPO}/{REV}/{path}'
        short=path.split('/')[-1]
        f=get_file('refs25/frozen/'+short,url,size=obj['size'])
        assert hashlib.sha1(b'blob '+str(obj['size']).encode()+b'\0'+f.read_bytes()).hexdigest()==obj['sha']
        data=pd.read_csv(f)
        z=data[data.dataset.isin(counts.index)&data.fold.eq(0)]
        files.append(dict(source=path,n=len(data),overlap=len(z),url=url,sha256=shafile(f)))
        for (d,k,frac,n,m),group in z.groupby(['dataset','method','frac','n_train','n_test']):
            assert m==counts.loc[d,'TEST']
            if frac==1:
                assert n==counts.loc[d,'TRAIN']
            v=group.acc.to_numpy()
            assert (abs(v*m-np.round(v*m))<1.e-5).all()
            rows.append(dict(dataset=d,fold=0,source=short,method=k,frac=frac,
                    n_train=n,n_test=m,rows=len(v),seeds=group.seed.nunique(),mean=100*v.mean(),
                    minimum=100*v.min(),maximum=100*v.max(),top_hits=round(m*v.max()),
                    peak_seeds='|'.join(str(a) for a in group[group.acc==v.max()].seed.tolist())))
    save('25/forecaster_files',files)
    df=save('25/forecaster_results',rows)
    for key in ('mean','maximum'):
        select=df.loc[df.groupby(['dataset','frac'])[key].idxmax()]
        print(select.round(4).to_string(index=False))


if __name__=='__main__':
    run()
