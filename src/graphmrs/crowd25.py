"""Exploratory participant check after the frozen 25 score. Never selects against fold 0 TEST."""
from shared import OUT,WORK,save,table,np,pd,digest,shafile,get_file
from monster25 import obtain,INDEX,REVISIONS
from mrs25 import design,fit_full,infer_chunks,prepared,torch
from outer25 import diverse,combine
from policy import UNIVERSE,proposals
from execute import Program,TrialBank,warm
from panel25 import splits,hashes,DATASET_SEED
from verify25 import all_locked,read_frozen
from inference import contrast
from threadpoolctl import threadpool_limits
import sys
import json
import hashlib
import time
import gc

DATA='CrowdSourced'
S=DATASET_SEED
HERE='25/crowd/'
RAW=WORK/'crowd25'
RAW.mkdir(exist_ok=True)
EXTRA={'locked':'05.09.2.1','normalize':'05.-1.0.1','difference':'09.-1.0.1',
       'concatenate':'05.09.1.1','linear':'05.09.2.0'}


def groups():
    all_locked()
    check=table('25/monster_split')
    tested=check[check.dataset==DATA]
    assert len(tested)==2 and (tested.float32_exact==tested.n).all() and tested.label_mismatch.sum()==0
    rev=REVISIONS[DATA]
    key=DATA+'_subject_id.csv'
    u=f'https://huggingface.co/datasets/monster-monash/{DATA}/resolve/{rev}/'+key
    meta=next(r for r in json.loads((WORK/'refs25'/(DATA+'-'+rev+'.json')).read_text(encoding='utf8'))
              if r['path']==key)
    f=get_file('refs25/mon/'+DATA+'/'+key,u,size=meta['size'])
    assert hashlib.sha1(b'blob '+str(meta['size']).encode()+b'\0'+f.read_bytes()).hexdigest()==meta['oid']
    pop=np.loadtxt(f,dtype=int)
    test=np.loadtxt(obtain(DATA,INDEX),dtype=int)
    tr=np.setdiff1d(np.arange(len(pop)),test)
    assert len(tr)==9456 and len(test)==2833 and len(set(pop[test]))==3 and len(set(pop[tr]))==10
    assert set(pop[tr]).isdisjoint(pop[test])
    path=obtain(DATA,DATA+'_X.npy')
    x=np.load(path,mmap_mode='r',allow_pickle=False)
    y=np.load(obtain(DATA,DATA+'_y.npy'),mmap_mode='r',allow_pickle=False).reshape(-1)
    return x,y,pop,tr,test


def build(x,y,arms):
    plans={}
    for arm in arms:
        if arm=='draw':
            picks=proposals(np.full(len(UNIVERSE),1./len(UNIVERSE),dtype='f4'),S)
            plans[arm]=[UNIVERSE[i] for i in picks]
        else:
            plans[arm]=[Program.read(r['program']) for r in design(x,y,'D',S,arm=='uniform')]
    if 'draw' in plans:
        assert set(plans['draw'])==set(plans['uniform'])
    keys=hashes(x)
    short={m:diverse(v) for m,v in plans.items()}
    perf={p:[] for p in sorted(set(sum(short.values(),[])))}
    for r in range(3):
        a,b=splits(y,keys,S+r)
        bank=TrialBank(x[a],y[a],x[b])
        for p in perf:
            labels,_=bank.fit_one(p)
            perf[p].append(float(np.mean(labels==y[b])))
    rows=[]
    for key,ps in short.items():
        assert ps[0]==plans[key][0] and len(ps)==4
        vals=np.array([np.mean(perf[p]) for p in ps])
        weights=vals**4
        weights=weights/weights.sum() if weights.sum() else np.ones(4)*.25
        for name,chosen in [(key,0),(key+'_search',int(vals.argmax()))]:
            rows.append(dict(method=name,program=ps[chosen].code,weight=1.,inner=vals[chosen]))
        for v,w,p in zip(vals,weights,ps):
            rows.append(dict(method=key+'_vote',program=p.code,weight=w,inner=v))
    return pd.DataFrame(rows)


def predictions(x,y,q,fits,key):
    result={}
    stats=[]
    base=RAW/str(key)
    base.mkdir(exist_ok=True)
    # These files are for this fixed replay only. A new run should use a fresh MRS_WORK.
    for code in sorted(fits.program.unique()):
        dest=base/(code+'.npz')
        if not dest.exists():
            t=time.perf_counter()
            m,ii=fit_full(Program.read(code),x,y,S)
            fitted=time.perf_counter()
            hat=infer_chunks(m,q,113)
            end=time.perf_counter()
            tmp=dest.with_suffix('.part.npz')
            np.savez(tmp,hat=hat,fit=fitted-t,pred=end-fitted,n=len(ii))
            tmp.replace(dest)
            del m
        with np.load(dest,allow_pickle=False) as data:
            h=data['hat']
            assert len(q)==len(h) and set(h)<=set(np.unique(y))
            result[code]=h
            stats.append(dict(fold=key,program=code,trained=int(data['n']),fit=float(data['fit']),
                         prediction=float(data['pred']),n=len(q),prediction_sha=digest(h.astype('<i8').tobytes())))
        print('predicted',key,code,len(result),fits.program.nunique(),flush=True)
    return result,pd.DataFrame(stats)


def values(y,h):
    assert len(y)==len(h) and set(y)=={0,1}
    ok=h==y
    return dict(n=len(y),hits=int(ok.sum()),accuracy=100*ok.mean(),balanced=100*np.mean(
                [ok[y==k].mean() for k in (0,1)]))


def verify():
    data,labels,pop,tr,te=groups()
    classes,y=np.unique(labels[tr],return_inverse=True)
    x=prepared(data[tr])
    selection=build(x,y,['uniform'])
    old,fits,res=read_frozen(DATA)
    rows=fits[fits.method.str.startswith('uniform')]
    assert rows.program.to_list()==selection.program.to_list()
    assert np.allclose(rows.weight,selection.weight,rtol=0,atol=1.e-10)
    raw,info=predictions(x,y,prepared(data[te]),selection,'frozen')
    for code,pred in raw.items():
        assert np.array_equal(pred,old[code])
    out=combine(selection,raw,2)
    for method,pred in out.items():
        assert np.array_equal(pred,old[method])
    save(HERE+'verified',info)
    truth=np.searchsorted(classes,labels[te])
    report=[]
    for j,value in enumerate(np.unique(pop[te])):
        idx=pop[te]==value
        for k in ('D','A','uniform','uniform_search','uniform_vote','D_search','D_vote','fixed','raw_boost'):
            pred=old[k].to_numpy()
            report.append(dict(person=j+1,method=k,**values(truth[idx],pred[idx]),
                   without=100*(pred[~idx]==truth[~idx]).mean()))
    df=save(HERE+'test_by_person',report)
    print(df.pivot(index='person',columns='method',values='accuracy').round(3).to_string())
    official=table('25/metrics')
    for method,v in df.groupby('method'):
        assert v.n.sum()==2833 and v.hits.sum()==official[(official.dataset==DATA)&(official.method==method)].hits.item()


def loo(numbers):
    data,labels,pop,tr,te=groups()
    # No outer queries or labels are returned to the inner selection or scoring routines.
    x=prepared(data[tr])
    people=pop[tr]
    y=labels[tr]
    del data,labels,pop,te
    for k in numbers:
        member=np.unique(people)[k]
        query=people==member
        assert np.unique(people[~query]).size==9
        classes,t=np.unique(y[~query],return_inverse=True)
        assert set(y[query])==set(classes)
        a=x[~query]
        fits=build(a,t,['uniform','draw','D'])
        extras=pd.DataFrame([dict(method=n,program=c,weight=1.,inner=np.nan) for n,c in EXTRA.items()])
        fits=pd.concat([fits,extras],ignore_index=True)
        model,stats=predictions(a,t,x[query],fits,k)
        all_predictions=combine(fits,model,2)
        assert len(all_predictions)==14
        actual=np.searchsorted(classes,y[query])
        scores=[]
        for name,h in all_predictions.items():
            f=fits[fits.method==name]
            scores.append(dict(fold=k,method=name,program=f.program.item() if len(f)==1 else 'vote',
                           **values(actual,h),prediction_sha=digest(h.astype('<i8').tobytes())))
        stats.to_csv(RAW/f'resources_{k}.csv',index=False)
        fits.assign(fold=k).to_csv(RAW/f'choices_{k}.csv',index=False)
        pd.DataFrame(scores).to_csv(RAW/f'scores_{k}.csv',index=False)
        print('completed person',k,len(stats),len(actual),flush=True)
        gc.collect()


def summary():
    def union(name):
        return save(HERE+name,pd.concat([pd.read_csv(RAW/f'{name}_{k}.csv') for k in range(10)],ignore_index=True))
    a=union('scores')
    assert len(a)==140 and not a.duplicated(['fold','method']).any()
    assert a.groupby('method').n.sum().eq(9456).all()
    c=union('choices')
    s=union('resources')
    assert not s.duplicated(['fold','program']).any()
    assert c.groupby(['fold','method']).weight.sum().between(.999999,1.000001).all()
    assert a.groupby('fold').n.nunique().eq(1).all()
    totals=a.groupby('method')[['n','hits']].sum()
    descript=a.groupby('method')[['accuracy','balanced']].mean()
    desc=save(HERE+'summary',descript.join(totals).reset_index())
    print(desc.sort_values('accuracy',ascending=False).round(3).to_string(index=False))
    tests=[]
    pairs=[('uniform'+extra,r+extra) for r in ('draw','D') for extra in ('_search','_vote')]
    pairs+=[('locked',n) for n in EXTRA if n!='locked']
    for metric in ('accuracy','balanced'):
        z=a.pivot(index='fold',columns='method',values=metric)
        for left,right in pairs:
            tests.append(dict(metric=metric,left=left,right=right,**contrast(z[left],z[right])))
    df=pd.DataFrame(tests)
    ordered=df.sign_p.sort_values()
    df['holm']=np.minimum(1,(ordered*np.arange(len(ordered),0,-1)).cummax())
    save(HERE+'tests',df)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        action=sys.argv[1]
        if action in ('verify','loo'):
            warm()
        if action=='verify':
            verify()
        elif action=='loo':
            loo([int(k) for k in sys.argv[2:]] or range(10))
        elif action=='summary':
            summary()
        else:
            raise ValueError(action)
