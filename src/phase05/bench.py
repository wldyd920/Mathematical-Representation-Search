"""Controlled activation tests. Only the training side of the phase 03 task is split."""
import os,sys,time
from pathlib import Path
from itertools import chain
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/phase03"))
from data import folds,KINDS,np,pd
from followup import follow_folds
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
SEEDS=(43,103,991)
OPS=dict(relu=F.relu,gelu=F.gelu,silu=F.silu,mish=F.mish,softplus=F.softplus,tanh=torch.tanh,
         sgelu=lambda x:torch.maximum(x,F.gelu(x)),ssilu=lambda x:torch.maximum(x,F.silu(x)),
         smish=lambda x:torch.maximum(x,F.mish(x)),elu=F.elu,leaky=F.leaky_relu,sin=torch.sin)
FAMILY=dict(relu="piecewise",leaky="piecewise",elu="piecewise",gelu="gate",silu="gate",mish="gate",
            sgelu="saturated",ssilu="saturated",smish="saturated",
            softplus="other",sin="other",tanh="other")


def save(stage,name,rows):
    target=ROOT/"results"/("phase"+stage)
    target.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(target/(name+".csv"),index=False,lineterminator="\n",float_format="%.10g")


def read(stage,name):
    return pd.read_csv(ROOT/"results"/("phase"+stage)/(name+".csv"))


def source(name):
    return "Sony" if name.startswith("SonyAIBO") else name


def tasks():
    for f in chain(folds(),follow_folds()):
        if f.seed==17:
            yield f


def split(f):
    rng=np.random.default_rng(5071)
    tr,va=[],[]
    for label in np.unique(f.y):
        ids=rng.permutation(np.flatnonzero(f.y==label))
        n=max(1,round(.25*len(ids)))
        va.extend(ids[:n])
        tr.extend(ids[n:])
    def cap(ids,limit):
        ids=np.asarray(ids)
        if len(ids)>limit:
            ids=train_test_split(ids,train_size=limit,random_state=714,stratify=f.y[ids])[0]
        return ids
    tr,va=cap(tr,512),cap(va,512)
    assert not set(tr)&set(va)
    a,b=f.inputs(tr,va)
    return prepare(a,f.y[tr],b,f.y[va])


def prepare(a,y,b,t):
    scaler=StandardScaler().fit(a)
    def data(x):
        return torch.tensor(np.clip(scaler.transform(x),-8,8),dtype=torch.float32)
    return data(a),torch.tensor(y,dtype=torch.long),data(b),torch.tensor(t,dtype=torch.long)


def describe(data):
    x,y=data[:2]
    x=x.numpy().astype(float)
    y=y.numpy()
    counts=np.bincount(y)
    assert counts.min()>0
    p=counts/len(y)
    means=np.array([x[y==c].mean(0) for c in range(len(counts))])
    ratio=np.mean((means[y]-x.mean(0))**2)/max(x.var(),1e-8)
    return dict(n=len(y),width=x.shape[1],classes=len(counts),minority=min(p),majority=max(p),
                entropy=-sum(p*np.log(p)),signal=ratio,abs_mean=np.mean(abs(x)),
                kurtosis=np.mean(x**4),zeros=np.mean(abs(x)<1.e-7),
                rough=np.mean(np.diff(x,axis=1)**2) if x.shape[1]>1 else 0.)


class Net(nn.Module):
    def __init__(self,features,classes,op):
        super().__init__()
        self.hidden=nn.Linear(features,48)
        self.out=nn.Linear(48,classes)
        self.op=OPS[op]

    def forward(self,x):
        return self.out(self.op(self.hidden(x)))


def train(data,op,seed):
    x,y,v,t=data
    torch.manual_seed(seed)
    model=Net(x.shape[1],int(y.max())+1,op)
    optim=torch.optim.Adam(model.parameters(),lr=.01)
    times=0.
    start=time.perf_counter()
    for i in range(1,33):
        optim.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x),y)
        loss.backward()
        optim.step()
        if i in (8,32):
            times+=time.perf_counter()-start
            with torch.no_grad():
                pred=model(v).argmax(1)
                score=float((pred==t).double().mean()*100)
            assert np.isfinite(loss.item())
            yield dict(activation=op,seed=seed,steps=i,accuracy=score,ms=times*1000)
            start=time.perf_counter()


def main():
    rows,desc=[],[]
    warm=(torch.randn(32,3),torch.arange(32)%2)
    list(train(warm+warm,"relu",0))
    for i,f in enumerate(tasks()):
        d=split(f)
        desc.append(dict(dataset=f.name,group=source(f.name),kind=KINDS[f.name],validation=len(d[3]),**describe(d)))
        for seed in SEEDS:
            for op in np.random.default_rng(seed+i*31).permutation(list(OPS)):
                rows.extend(dict(dataset=f.name,**r) for r in train(d,op,seed))
        print(i+1,f.name,flush=True)
    assert len(desc)==35
    save("05","data",desc)
    save("05","trials",rows)


if __name__=="__main__":
    main()
