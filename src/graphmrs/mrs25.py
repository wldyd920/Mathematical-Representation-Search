"""Use frozen MRS on a new labeled, equal-length time-series classification problem."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from shared import HERE,seedof,shafile
from execute import compact,Candidate
from data22 import describe
from policy import CODES,UNIVERSE,proposals
from predictor import predict
from feedback import restore

WEIGHTS={"A":"15529bfa99a48853a5ddae740c486cf435a67e532c8439af46f7d052ebc21d0d",
         "D":"3701ce99475f9068fa9c09e85a1d780936bf4a2375fc715adc6a2118aad91a1c"}


def prepared(x):
    x=np.asarray(x,dtype='f4')
    if x.ndim==2:
        x=x[:,None,:]
    if x.ndim!=3 or min(x.shape)<=0:
        raise ValueError('required: (series, channels, steps) or (series, steps)')
    if not np.isfinite(x).all():
        x=x.copy()
        for i,j in np.argwhere(~np.isfinite(x).all(-1)):
            v=x[i,j]
            a=np.where(np.isfinite(v))[0]
            x[i,j]=np.interp(np.arange(len(v)),a,v[a]) if len(a) else 0.
    return compact(x)


def limit(y,cap,seed):
    if len(y)<=cap:
        return np.arange(len(y))
    r=np.random.default_rng(seed)
    ids=r.permutation(len(y))
    _,first=np.unique(y[ids],return_index=True)
    more=np.delete(ids,first)
    return r.permutation(np.r_[ids[first],more[:max(0,cap-len(first))]])


def fit_full(p,x,y,seed=2501):
    ix=limit(y,4096 if p.head<2 else 16384,seed)
    return Candidate(p,full=True,seed=seed).fit(x[ix],y[ix]),ix


def infer_chunks(m,x,step=128):
    return np.concatenate([m.predict(x[i:i+step]) for i in range(0,len(x),step)])


def design(x,y,state='D',seed=2501,uniform=False):
    path=HERE/(state+'.npz')
    if shafile(path)!=WEIGHTS[state]:
        raise ValueError("unexpected checkpoint")
    pred,gen=restore(path)
    z=describe(x,y)
    pi=gen.probabilities(z)[0]
    if uniform:
        pi=np.full_like(pi,1./len(pi))
    ids=proposals(pi,seed)
    ps=[UNIVERSE[i] for i in ids]
    values=predict(pred,z,ps)[0]
    order=np.argsort(-values[:,1],kind='stable')
    rows=[]
    for j in order:
        p=ps[j]
        a,r,t,b=values[j]
        rows.append(dict(**p.descriptor(),rank=len(rows)+1,policy=float(pi[ids[j]]),
                         expected_accuracy=float(a),score=float(r),
                         predicted_small_fit_s=float(np.exp(t)),small_matrix_bytes=float(np.exp(b))))
    return rows


def instructions(p):
    return [dict(node=j,operator=op,inputs=list(args),parameter=key)
            for j,(op,args,key) in enumerate(p.instructions())]


def design_and_fit(x,y,state='D',seed=2501,fit=True):
    from programs import Program
    x=prepared(x)
    y=np.asarray(y)
    if y.ndim!=1 or len(x)!=len(y):
        raise ValueError("one label per example is required")
    if y.dtype.kind in 'fc' and not np.isfinite(y).all():
        raise ValueError("nonfinite labels")
    classes,ids=np.unique(y,return_inverse=True)
    if not 2<=len(classes)<=min(4096,len(y)):
        raise ValueError("classification requires 2 to 4096 classes")
    rows=design(x,ids,state,seed)
    p=Program.read(rows[0]['program'])
    item=dict(state=state,seed=seed,training_shape=list(x.shape),classes=classes.tolist(),
              program=rows[0]['program'],formula=p.formula(),instructions=instructions(p),
              candidates=rows,scope='Forecast learned on small fits, not calibrated for the expanded refit.')
    if not fit:
        return item,None
    model,ii=fit_full(p,x,ids,seed)
    item.update(fit_rows=len(ii))
    return item,model


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('train',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--query',type=Path)
    parser.add_argument('--state',choices=['A','D'],default='D')
    parser.add_argument('--seed',type=int,default=2501)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("choose an unused output folder")
    with np.load(args.train,allow_pickle=False) as data:
        x,y=data['X'],data['y']
    report,m=design_and_fit(x,y,args.state,args.seed,fit=args.query is not None)
    if args.query is not None:
        q=np.load(args.query,allow_pickle=False)
        if x.shape[1:]!=q.shape[1:]:
            raise ValueError('query must use the same channel order and length')
        labels=np.asarray(report['classes'])[infer_chunks(m,prepared(q))]
    args.output.mkdir(parents=True)
    if args.query is not None:
        np.save(args.output/'predictions.npy',labels,allow_pickle=False)
    (args.output/'design.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(report['formula'])


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
