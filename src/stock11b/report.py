"""Paired circular date-block intervals and sanity checks. Never resample individual stocks."""
from experiment import TEMP,OUT,write,np,pd,daily,stocks
from sklearn.metrics import balanced_accuracy_score,matthews_corrcoef

def metric(key,scope,d,cols):
    for name in cols:
        y=d.actual;p=d[name]
        yield dict(dataset=key,scope=scope,method=name,observations=len(d),dates=d.date.nunique(),
                   symbols=d.symbol.nunique(),accuracy=100*(y==p).mean(),
                   balanced=100*balanced_accuracy_score(y,p),mcc=matthews_corrcoef(y,p),
                   actual_up=100*y.mean(),predicted_up=100*p.mean(),
                   correct_up=int(((y==1)&(p==1)).sum()),correct_non_up=int(((y==0)&(p==0)).sum()))

def compare(key,counts,cols,length):
    rng=np.random.default_rng(11611)
    boot=np.zeros((10000,len(cols)+1),dtype=float)
    for year,g in counts.groupby(counts.index.year):
        n=len(g)
        starts=rng.integers(n,size=(len(boot),(n+length-1)//length))
        ix=(starts[:,:,None]+np.arange(length))%n
        ix=ix.reshape(len(boot),-1)[:,:n]
        data=g[['n']+cols].values
        for j in range(len(cols)+1):boot[:,j]+=data[ix,j].sum(1)
    for j,c in enumerate(cols[1:],start=2):
        diffs=100*(boot[:,1]-boot[:,j])/boot[:,0]
        lo,hi=np.quantile(diffs,[.025,.975])
        yield dict(dataset=key,baseline=c,block=length,delta=100*(counts.B11-counts[c]).sum()/counts.n.sum(),
                   low=lo,high=hi)

def check():
    # Swapping the target price must not change the input window.
    s=pd.Series(np.arange(100.,165.),index=pd.date_range('2000-01-01',periods=65))
    x,y,_,_=daily(s)
    s.iloc[61]=1.
    a,b,_,_=daily(s)
    assert np.array_equal(x[0],a[0]) and y[0]!=b[0]
    s.iloc[60]=np.nan
    assert len(daily(s)[0])==0
    for key in ['stocks','sp500']:
        split=pd.read_csv(OUT/(key+'_splits.csv'))
        u=split.loc[split.used==1]
        assert (u.last_train_target<=u.first_origin).all() and (u.first_origin<u.first_target).all()
        assert (u.train>=120).all()
        assert u.test.sum()==len(pd.read_csv(TEMP/(key+'.csv')))

def main():
    check()
    scores=[];intervals=[];assets=[]
    for key in ('stocks','sp500','dow'):
        d=pd.read_csv(TEMP/(key+'.csv'),parse_dates=['date'])
        cols=list(d.columns[3:])
        assert cols[0]=='B11' and np.isin(d[['actual']+cols].values,[0,1]).all()
        assert d.date.is_monotonic_increasing and not d.duplicated(['symbol','date']).any()
        scores.extend(metric(key,'all',d,cols))
        if key=='dow':
            scores.extend(metric(key,'without_last',d[d.date<d.date.max()],cols))
        else:
            for year,u in d.groupby(d.date.dt.year):scores.extend(metric(key,str(year),u,cols))
        wins=d[cols].eq(d.actual,axis=0).astype(int)
        wins.insert(0,'n',1)
        counts=wins.groupby(d.date).sum()
        if key=='stocks':
            write(counts.reset_index(),OUT/'daily_hits.csv')
            for ticker,u in d.groupby('symbol'):
                assets.append(dict(ticker=ticker,n=len(u),**{k:100*(u[k]==u.actual).mean() for k in cols}))
        for size in ([3] if key=='dow' else [20,5,60]):intervals.extend(compare(key,counts,cols,size))
    summary=pd.DataFrame(scores)
    ci=pd.DataFrame(intervals)
    write(summary,OUT/'summary.csv');write(ci,OUT/'paired.csv');write(pd.DataFrame(assets),OUT/'tickers.csv')
    print(summary[(summary.scope=='all')|(summary.method=='B11')].drop(columns=['correct_non_up','correct_up']).round(3).to_string(index=False))
    print(ci[ci.block.isin([3,20])].round(3).to_string(index=False))
if __name__=='__main__':main()
