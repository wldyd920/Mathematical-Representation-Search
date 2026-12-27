"""Use only the older tasks for determining the list length. Transforms shared here only."""
from inputs import np,pd,labels,ROOT,OUT,G,H,T,U,IDS,save,read,hashlib,time
from learn import archive,HELD,TEST,read1
from bank import CACHE as FIRST
from library import NAMES,sample,build
from shortlist import ensemble,views
from operators import metric

def old_eval(d):
    for tag,tasks in [('dev',IDS),('g',G),('h',H),('u',U),('transfer',T)]:
        if d in tasks:return read(d,'TEST',tag)
    fn=d+'_TEST.ts'
    if d in HELD:
        f=TEST/fn
        ref=pd.read_csv(ROOT/'results/cycle2/held_files.csv')
    else:
        f=FIRST/fn
        ref=pd.concat([pd.read_csv(ROOT/('results/'+k+'.csv')) for k in
                       ('phase03/sources','phase03/extra_sources','phase11/sources','phase11b/sources')])
    assert hashlib.sha256(f.read_bytes()).hexdigest() in set(ref[ref.file==fn].sha256)
    x,y=read1(f)
    return x[:,None,:],y

def main():
    cv=pd.read_csv(OUT/'cv.csv')
    rows=[]
    for d,load in archive():
        x,y=load();v,t=old_eval(d)
        if x.ndim==2:x=x[:,None,:]
        assert set(t)<=set(y)
        test=np.searchsorted(np.unique(y),t)
        Y=labels(y)
        tr=sample(Y,144)
        ix=np.random.default_rng(1110).permutation(len(t))[:64]
        x,Y,v,t=x[tr],Y[tr],v[ix],test[ix]
        bank={k:build(k,x,v) for k in NAMES}
        basic={k:views(k,g,Y) for k,g in bank.items()}
        item=dict(dataset=d,train=len(Y),test=len(t),channels=x.shape[1])
        item['full']=metric(ensemble(bank,Y,basic)[0],t)
        for r in cv.loc[(cv.dataset==d)&cv.k.isin([3,4,6])].itertuples():
            sub={k:bank[k] for k in r.selected.split('|')}
            item[r.rule+str(r.k)]=metric(ensemble(sub,Y,basic)[0],t)
        rows.append(item)
        print(len(rows),d,flush=True)
    save(rows,'development')
    res=pd.DataFrame(rows)
    print(res.groupby(res.channels>1).mean(numeric_only=True).T.round(3))
    print(res.mean(numeric_only=True).round(3))
if __name__=='__main__':main()
