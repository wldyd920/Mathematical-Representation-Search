"""Rebuild only the preregistered sensitivity folds, after the official score."""
import numpy as np
import pandas as pd
from aeon.benchmarking.resampling import stratified_resample_data_indices
from folds18 import UCR,UEA,path,validate,local
from tasks import RES,CACHE,origin,truth,lines,digest,save,_path
from lock18 import verify
from extra_scores import read
from supplement18 import filename

SCOPE=UCR+UEA
OUT=RES/'18'


def gate():
    verify()
    q=pd.read_csv(OUT/'test_comparison.csv')
    assert set(q[q.pool=='sealed'].dataset)>=set(SCOPE)
    assert q.mrs.notna().all()
    validate()
    return q.set_index('dataset')


def labels(d):
    f=_path('sealed',d,'TRAIN')
    y=np.array([v.strip().lower() for _,v in lines(f)])
    t=truth(d)
    classes=np.unique(y)
    assert np.array_equal(np.unique(t),classes),d
    with f.open(encoding='latin1') as file:
        hdr=next(l.strip().lower().split()[2:] for l in file if l.lower().startswith('@classlabel'))
    assert set(classes)==set(hdr)
    return np.searchsorted(classes,np.r_[y,t]).astype(np.int64),len(y),np.searchsorted(classes,hdr)


def java_permuter(seed):
    """Java's published Random(seed).nextInt(bound) and Weka Instances.randomize."""
    mask=(1<<48)-1
    state=(int(seed)^0x5deece66d)&mask

    def bounded(n):
        nonlocal state
        while True:
            state=(state*0x5deece66d+11)&mask
            u=state>>17
            if (n&(n-1))==0:
                return (u*n)>>31
            v=u%n
            if u-v+n-1<1<<31:
                return v

    def shuffle(arr):
        for i in range(len(arr)-1,0,-1):
            j=bounded(i+1)
            arr[i],arr[j]=arr[j],arr[i]

    return shuffle


def stratify(y,n,k,method,order=None):
    """Return ordered pooled indices. Index zero always means the archive split."""
    if k==0:
        return np.arange(n,dtype=np.int64),np.arange(n,len(y),dtype=np.int64)
    if method=='python':
        shuffle=np.random.RandomState(k).shuffle
        order=np.unique(y[:n])
    elif method=='java':
        shuffle=java_permuter(k)
        assert order is not None
    else:
        raise ValueError(method)
    tr=[];te=[]
    for label in order:
        ix=np.flatnonzero(y==label)
        m=int((y[:n]==label).sum())
        shuffle(ix)
        tr.append(ix[:m]);te.append(ix[m:])
    return np.concatenate(tr).astype(np.int64),np.concatenate(te).astype(np.int64)


def split(d,k,y,n,style):
    if style=='python' or k==0:
        return stratify(y,n,k,'python')
    assert d in UCR and style=='tiger'
    i=np.atleast_1d(np.loadtxt(path(d,k),dtype=np.int64))
    j=np.setdiff1d(np.arange(len(y),dtype=np.int64),i)
    return i,j


def compare(a,b):
    return np.array_equal(a,b),np.array_equal(np.sort(a),np.sort(b))


def inspect(d,k,y,n,order,style):
    i,j=split(d,k,y,n,style)
    a,b=stratify(y,n,k,'python')
    if k:
        u,v=stratified_resample_data_indices(y[:n],y[n:],random_state=k)
        assert np.array_equal(a,u) and np.array_equal(b,v)
    assert len(i)==n and len(j)==len(y)-n and np.array_equal(np.sort(np.r_[i,j]),np.arange(len(y))), (d,k)
    dist=np.bincount(y[i],minlength=int(y.max()+1))-np.bincount(y[:n])
    rec=dict(dataset=d,group=origin(d),protocol=style,resample=k,train=len(i),test=len(j),
             class_difference=int(np.abs(dist).sum()//2),classes=len(np.unique(y[i])),
             train_hash=digest(i),test_hash=digest(j),pooled_yhash=digest(y),
             training_only=digest(y[i]))
    for s,pair in [('python',(a,b)),('java',stratify(y,n,k,'java',order))]:
        for subset,x,z in zip(['train','test'],(i,j),pair):
            ok,same=compare(x,z)
            rec[s+'_'+subset+'_order']=ok
            rec[s+'_'+subset+'_set']=same
    if d in UCR:
        idx=np.atleast_1d(np.loadtxt(path(d,k),dtype=np.int64))
        rec['file_order'],rec['file_set']=compare(i,idx)
    return rec


def ts_table(multi):
    return pd.read_csv(filename('TS-ICL-v2-UEA')) if multi else read('tsicl',[])


def ts_check(d,row,table):
    name=local(d)
    q=table[table.dataset==name]
    if q.empty:
        return 'absent'
    assert len(q)==30 and sorted(q['resample'].tolist())==list(range(30))
    for key,col in [('n_train','train'),('n_test','test'),('n_channels','channels'),('length','length'),
                     ('n_classes','classes')]:
        if key in q and not (q[key]==row[col]).all():
            return 'different-'+key
    if d!=name:
        return 'alias'
    return 'shape'


def audit():
    meta=gate()
    records=[];report=[]
    t1=ts_table(False);t2=ts_table(True)
    for d in SCOPE:
        row=meta.loc[d]
        y,n,order=labels(d)
        assert n==row.train and len(y)-n==row.test and digest(y[:n])==row.yhash
        style='tiger' if d in UCR else 'python'
        q=pd.DataFrame([inspect(d,k,y,n,order,style) for k in range(30)])
        status=ts_check(d,row,t1 if d in UCR else t2)
        records.append(q)
        s=q[q['resample']!=0]
        # Only a different split membership, on a matching task, needs new fits.
        extra=d in UCR and status=='shape' and not s.python_train_set.all()
        report.append(dict(dataset=d,group=origin(d),primary=style,ts_icl=status,
                extra_python=extra,folds=len(s),different_class_count=int((s.class_difference>0).sum()),
                python_set=int(s.python_train_set.sum()),python_order=int(s.python_train_order.sum()),
                python_test_order=int(s.python_test_order.sum()),java_set=int(s.java_train_set.sum()),
                java_order=int(s.java_train_order.sum()),java_test_order=int(s.java_test_order.sum()),
                file_zero=bool(q.file_set.iloc[0]) if d in UCR else None))
        if extra:
            records.append(pd.DataFrame([inspect(d,k,y,n,order,'python') for k in range(30)]))
    z=save(pd.concat(records,ignore_index=True),'18/split_checks')
    tab=save(report,'18/split_summary')
    print(tab.to_string(index=False))
    assert not z.duplicated(['dataset','protocol','resample']).any()
    assert (z.class_difference==0).all(), 'Check version and index mapping before any fitting.'


def test():
    a=np.arange(10)
    java_permuter(1)(a)
    assert a.tolist()==[6,9,7,8,4,2,0,3,1,5]
    y=np.array([2,0,1,1,2,0,2,0,2,1,0,1,2])
    for k in range(1,30):
        a,b=stratify(y,6,k,'python')
        u,v=stratified_resample_data_indices(y[:6],y[6:],random_state=k)
        assert np.array_equal(a,u) and np.array_equal(b,v)
        j,h=stratify(y,6,k,'java',[0,1,2])
        assert np.array_equal(np.sort(np.r_[j,h]),np.arange(len(y)))
        assert np.array_equal(np.bincount(y[j]),np.bincount(y[:6]))
    print('synthetic split tests OK')


if __name__=='__main__':
    import sys
    if 'test' in sys.argv:
        test()
    else:
        audit()
