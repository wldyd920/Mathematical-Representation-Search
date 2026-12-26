"""Original MRS 11B, chronological annual refits. No price rows in the repository."""
import os,sys,time
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from fetch import CACHE,OUT,ROOT,inventory,download
sys.path.insert(0,str(ROOT/'src/phase11b'))
from classifier import SignalClassifier
from local import fit_score
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from zipfile import ZipFile

TEMP=CACHE/'runs'
TEMP.mkdir(exist_ok=True)
def write(frame,path):
    frame.to_csv(path,index=False,lineterminator='\n',float_format='%.10g')

def daily(p):
    """62 prices. Returns 1..60 seen at close, direction of return 61 is the label."""
    assert p.index.is_monotonic_increasing and p.index.is_unique
    w=np.lib.stride_tricks.sliding_window_view(p.to_numpy(float),62)
    ok=(np.isfinite(w)&(w>0)).all(1)
    a=w[ok]
    x=np.diff(np.log(a[:,:-1]),axis=1)
    y=(a[:,-1]>a[:,-2]).astype(int)
    target=p.index[61:][ok]
    features_end=p.index[60:-1][ok]
    assert (features_end<target).all() and x.shape==(len(y),60)
    return x,y,features_end,target

def estimates(x,y,v):
    raw=make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=1000))
    model=SignalClassifier().fit(x,y)
    pred=model.predict(v)
    return dict(B11=pred,up=np.ones(len(v),dtype=int),
                majority=np.repeat(int(y.mean()>.5),len(v)),
                previous=(v[:,-1]>0).astype(int),
                logistic=raw.fit(x,y).predict(v),single=fit_score(x,y,v,'single')[0])

def stocks():
    def read(name):
        df=pd.read_csv(CACHE/name,usecols=['Date','Close'],parse_dates=['Date']).set_index('Date')
        assert df.index.is_unique
        return df.Close.sort_index()
    calendar=read('AAPL.csv').index
    data={}
    for row in inventory():
        name=row['file']
        if name not in ('dow.zip','sp500.csv'):
            s=read(name)
            assert s.index.isin(calendar).all()
            data[name[:-4]]=s.reindex(calendar)
    assert len(data)==88
    return data

def evaluate(data,years,key):
    pools=[]; audit=[]; start=time.perf_counter()
    panels={d:daily(p) for d,p in data.items()}
    for year in years:
        pieces=[];train_x=[];train_y=[];eval_x=[]
        for sym,(x,y,end,date) in panels.items():
            train=date.year<year
            test=date.year==year
            eligible=train.sum()>=120 and len(np.unique(y[train]))==2 and test.any()
            audit.append(dict(symbol=sym,year=year,train=train.sum(),test=test.sum(),
                       used=int(eligible),last_train_target=date[train].max() if train.any() else None,
                       first_origin=end[test].min() if test.any() else None,
                       first_target=date[test].min() if test.any() else None))
            if not eligible:continue
            assert date[train].max()<=end[test].min()<date[test].min()
            a,b,v=x[train],y[train],x[test]
            pred=estimates(a,b,v)
            pieces.append(pd.DataFrame(dict(symbol=sym,date=date[test],actual=y[test],**pred)))
            train_x.append(a);train_y.append(b);eval_x.append(v)
            if len(pieces)%25==0:print(key,year,len(pieces),round(time.perf_counter()-start,1),flush=True)
        block=pd.concat(pieces,ignore_index=True)
        if len(pieces)>1:
            # Same date boundary across all stocks. No evaluation-year labels are pooled.
            combined=SignalClassifier().fit(np.vstack(train_x),np.concatenate(train_y))
            block['pooled']=combined.predict(np.vstack(eval_x))
        pools.append(block)
        print(key,year,len(block),round(time.perf_counter()-start,1),flush=True)
    all_rows=pd.concat(pools,ignore_index=True).sort_values(['date','symbol'])
    assert not all_rows.duplicated(['symbol','date']).any()
    write(pd.DataFrame(audit),OUT/(key+'_splits.csv'))
    write(all_rows,TEMP/(key+'.csv'))

def weekly():
    with ZipFile(CACHE/'dow.zip') as z:
        d=pd.read_csv(z.open('dow_jones_index.data'))
    d['date']=pd.to_datetime(d.date,format='%m/%d/%Y')
    a=[];b=[];v=[];t=[];keys=[];train_dates=[]
    for s,u in d.sort_values('date').groupby('stock'):
        cur=np.log(u.close.str[1:].astype(float).values/u.open.str[1:].astype(float).values)
        dates=u.date.to_numpy()
        q=u.quarter.to_numpy()
        truth=(u.percent_change_next_weeks_price>0).astype(int).to_numpy()
        assert np.array_equal(truth[:-1],cur[1:]>0)
        for j in range(8,len(u)):
            row=cur[j-8:j+1]
            if q[j]==1 and q[j+1]==1:
                a.append(row);b.append(truth[j]);train_dates.append(dates[j+1])
            elif q[j]==2:
                v.append(row);t.append(truth[j]);keys.append((s,dates[j]))
    out=pd.DataFrame(keys,columns=['symbol','date'])
    assert len(out)==390 and max(train_dates)<out.date.min()
    out['actual']=t
    for k,p in estimates(np.array(a),np.array(b),np.array(v)).items():out[k]=p
    assert (out.single==out.B11).all()
    write(out.sort_values(['date','symbol']),TEMP/'dow.csv')
    print('Weekly train rows',len(b),'dates',len(set(train_dates)),flush=True)

if __name__=='__main__':
    for row in inventory():download((row['file'],row['url'],row['sha256']))
    weekly()
    sp=pd.read_csv(CACHE/'sp500.csv',parse_dates=['observation_date'],index_col=0,na_values=['.']).SP500.dropna()
    evaluate({'SP500':sp},range(2021,2026),'sp500')
    evaluate(stocks(),[2015,2016],'stocks')
