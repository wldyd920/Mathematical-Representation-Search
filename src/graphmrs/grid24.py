"""Exploratory after the 20-source primary estimates. No updates or selection changes."""
import sys
import time
import argparse
from shared import WORK,OUT,np,pd,save,table,seedof,digest,shafile
from data22 import reps,stage_split,describe
from programs import all_programs
from execute import TrialBank,warm
from threadpoolctl import threadpool_limits

D=WORK/'grid24-v2'
D.mkdir(exist_ok=True)


def fold(d):
    path=D/(d+'.csv')
    if path.exists():
        return
    x,y,q,t,meta=stage_split(d)
    bank=TrialBank(x,y,q)
    rows=[]
    ps=all_programs()
    start=time.perf_counter()
    for k in np.random.default_rng(seedof(d)).permutation(len(ps)):
        p=ps[k]
        yhat,s=bank.fit_one(p)
        rows.append(dict(dataset=d,program=p.code,index=k,hits=(yhat==t).sum(),n=len(t),
                         pred_hash=digest(yhat.astype('<i8').tobytes()),**s))
        if len(rows)%256==0:
            print('grid',d,len(rows),round(time.perf_counter()-start,2),flush=True)
    dest=path.with_suffix('.part')
    pd.DataFrame(rows).sort_values('index').to_csv(dest,index=False,float_format='%.12g')
    dest.replace(path)


def check():
    df=pd.concat([pd.read_csv(D/(d+'.csv')) for d in reps('transfer')])
    assert len(df)==20*1024 and df.groupby('dataset').program.nunique().min()==1024
    dup=df.merge(table('24/fits'),on=['dataset','program'],validate='one_to_one')
    assert len(dup)==len(table('24/fits'))
    assert (dup.pred_hash_x==dup.pred_hash_y).all()
    print('confirmed predictions',len(dup))
    df.to_csv(OUT/'24/grid.csv.gz',index=False,float_format='%.12g',lineterminator='\n',
              compression=dict(method='gzip',mtime=0,compresslevel=5))
    return df


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--worker',type=int)
    a.add_argument('--workers',type=int,default=2)
    args=a.parse_args()
    if args.worker is None:
        check()
    else:
        with threadpool_limits(1):
            warm()
            for i,d in enumerate(reps('transfer')):
                if i%args.workers==args.worker:
                    fold(d)
