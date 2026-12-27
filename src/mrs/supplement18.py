"""Public score checks beyond the primary tables. No evaluator is imported by training."""
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import pandas as pd
import requests
from tasks import save
from public_scores import REF,hashes
from score18 import rd
from extra_scores import alias
from folds18 import UEA
from lock18 import verify

AEON='c3eeddb10224710d30cf511c24b3863881f39e7a'
TS='8eb749aaa587a61f4ab84634c1b73aef0d558844'
HISTORIC=['1NN-DTW-A','1NN-DTW-D','1NN-DTW-I','Arsenal','CIF','DrCIF','HC1','HC2','InceptionT','MUSE',
          'MrSEQL','RISE','ROCKET','RSF','ResNet','STC','TDE','TSF','TapNet','cBOSS']


def filename(tag):
    return REF/('official18-'+tag+'.csv')


def url(tag):
    if tag=='TS-ICL-v2-UEA':
        return 'https://raw.githubusercontent.com/edf-lab/ts-icl/'+TS+'/bench/uea/reference/tsicl_v2_uea_30_resamples.csv'
    if tag not in HISTORIC:
        raise KeyError(tag)
    base='https://raw.githubusercontent.com/time-series-machine-learning/tsml-eval/'+AEON
    return base+'/results/classification/Multivariate/'+tag+'_accuracy.csv'


def retrieve(tag):
    f=filename(tag)
    if not f.exists():
        for i in range(4):
            try:
                r=requests.get(url(tag),timeout=70)
                r.raise_for_status()
                tmp=f.with_suffix('.part')
                tmp.write_bytes(r.content)
                tmp.replace(f)
                break
            except requests.RequestException:
                if i==3:
                    raise
                time.sleep(5*(i+1))
    return dict(source=tag,url=url(tag),sha256=hashes(f)[0])


def as_score(d,source,method,meta,value,digits,condition):
    n=meta.test
    assert np.isfinite(value) and 0<=value<=1
    n_hit=round(value*n)
    tol=5.0001*10**(-digits-1)
    if abs(n_hit/n-value)>tol or tol*n>=.5:
        condition='check-test-count'
    if d=='BenzeneConcentration_disc_nmv':
        condition='check-version'
    ok=not condition.startswith('check')
    return dict(dataset=d,source=source,method=method,condition=condition,fraction=value,
           accuracy=100*n_hit/n if ok else 100*value,n=n,hits=n_hit if ok else None)


def gather():
    field=rd('test_comparison')
    with ThreadPoolExecutor(3) as ex:
        manifest=list(ex.map(retrieve,['TS-ICL-v2-UEA',*HISTORIC]))
    save(manifest,'18/supplement_sources')
    ts=pd.read_csv(filename('TS-ICL-v2-UEA'))
    ts=ts[ts['resample']==0].set_index('dataset')
    assert ts.index.is_unique
    historic={k:pd.read_csv(filename(k),index_col=0) for k in HISTORIC}
    auth=[]
    for r in field[field.channels>1].itertuples():
        d=r.dataset
        if d in ts.index:
            a=ts.loc[d]
            check=a.n_channels==r.channels and a.length==r.length and a.n_train==r.train
            auth.append(as_score(d,d,'TS-ICL-v2-auto_cov',r,float(a.auto_cov),6,
                               'pretrained-uea' if check else 'check-shape'))
        for model,raw in historic.items():
            assert raw.index.is_unique and '0' in raw
            key=d if d in raw.index else alias(d)
            if key not in raw.index or pd.isna(raw.loc[key,'0']):
                continue
            status='historic' if key==d else 'historic-alias'
            auth.append(as_score(d,key,'UEA-'+model,r,float(raw.loc[key,'0']),7,status))
    q=save(auth,'18/supplement','%.15g')
    return q


def summary(extra):
    a=rd('test_comparison')
    p=rd('test_public').rename(columns={'status':'condition'})
    o=rd('other_scores').rename(columns={'matched':'source'})
    g=pd.concat([p,o,extra],ignore_index=True)[['dataset','source','method','condition','accuracy']]
    g['use']=~g.condition.str.startswith('check')&(g.condition!='partial')&g.accuracy.notna()
    save(g,'18/all_public','%.15g')
    out=[]
    for m in a.itertuples():
        v=g[(g.dataset==m.dataset)&g.use]
        row=dict(dataset=m.dataset,pool=m.pool,train=m.train,test=m.test,channels=m.channels,
                 mrs=m.mrs,selected=m.mrs_pick,correct=m.mrs_correct,public=m.best,
                 direct_n=m.public_n,direct_gap=m.gap,leaders=m.leaders,
                 mrh=m.mrh,vs_mrh=m.mrs-m.mrh,speed_ratio=m.ratio)
        for k in ['expanded','same_name']:
            u=v if k=='expanded' else v[v['source']==m.dataset]
            highest=u.accuracy.max()
            best=u[(u.accuracy-highest).abs()<1.e-6]
            gap=m.mrs-highest
            row.update({k:highest,k+'_gap':gap,k+'_methods':'|'.join(best.method),
                   k+'_conditions':'|'.join(best.condition),k+'_n':len(u),
                   k+'_relative_pct':gap/highest*100 if highest>0 else None})
        out.append(row)
    board=save(out,'18/leader_check','%.14g')
    print('additional sources',extra.groupby('condition').size().to_dict())
    print('equal or above a screening maximum')
    print(board[(board.direct_gap>=-1.e-6)|(board.expanded_gap>=-1.e-6)][[
          'dataset','pool','mrs','public','direct_gap','expanded','expanded_methods']].round(4).to_string(index=False))


if __name__=='__main__':
    verify()
    summary(gather())
