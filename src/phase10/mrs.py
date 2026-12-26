from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/phase05"))
from bench import read,save,np,pd,torch,nn,F,SEEDS,OPS,source,split,tasks,time
from predict import SIG,NAMES,bootstrap
sys.path.insert(0,str(ROOT/"src/phase07"))
from network import Network
sys.path.insert(0,str(ROOT/"src/phase08"))
sys.path.insert(0,str(ROOT/"src/phase06"))
from rules import fit as fit_once
from search import propose
from bench import prepare
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import json

FORMULAS=dict(relu="max(0,z)",gelu="z*Phi(z)",silu="z*sigmoid(z)",
              mish="z*tanh(softplus(z))",softplus="log(1+exp(z))",
              tanh="tanh(z)",sgelu="max(z,GELU(z))",ssilu="max(z,SiLU(z))",
              smish="max(z,Mish(z))",elu="ELU(z,1)",leaky="max(z,0.01*z)",sin="sin(z)")


def encode(x,schema):
    x=np.asarray(x,dtype=object)
    x=x.reshape(len(x),-1)
    if x.shape[1]!=len(schema):
        raise ValueError("Feature count mismatch")
    parts=[]
    for i,field in enumerate(schema):
        if isinstance(field,list):
            values=pd.Series(x[:,i],dtype=object).where(pd.notna(x[:,i]),"__NA__").astype(str).to_numpy()
            parts.append((values[:,None]==np.asarray(field)[None,:]).astype(float))
        else:
            a=np.asarray(x[:,i],float)
            parts.append(np.where(np.isfinite(a),a,field)[:,None])
    return np.hstack(parts)


def learn(x,categorical):
    a=np.asarray(x,dtype=object).reshape(len(x),-1)
    schema=[]
    for i,v in enumerate(a.T):
        if i in categorical:
            schema.append(sorted(set(pd.Series(v,dtype=object).where(pd.notna(v),"__NA__").astype(str))))
        else:
            z=np.asarray(v,float)
            z=z[np.isfinite(z)]
            schema.append(float(np.median(z)) if z.size else 0.)
    return schema


def partition(y,seed=5071):
    rng=np.random.default_rng(seed)
    train,val=[],[]
    for c in np.unique(y):
        ids=rng.permutation(np.flatnonzero(y==c))
        if len(ids)<2:
            raise ValueError("Need at least two examples per class")
        n=max(1,round(len(ids)*.25))
        train.extend(ids[n:])
        val.extend(ids[:n])
    def cap(ix):
        ix=np.asarray(ix)
        if len(ix)>512:
            return train_test_split(ix,train_size=512,random_state=714,stratify=y[ix])[0]
        return ix
    return cap(train),cap(val)


def search(d,method="gp",rule="plain",seeds=SEEDS,cache=None):
    if cache is None:
        cache={}
    if method not in ("gp","diverse","relu"):
        raise ValueError(method)
    seen,obs=[],[]
    history=[]
    for step in range(1 if method=="relu" else 4):
        idx=0 if method=="relu" else propose(method,seen,obs,np.zeros(12),None)
        name=NAMES[idx]
        if name not in cache:
            runs=[fit_once(d,"shallow",name,rule,seed)[0][-1] for seed in seeds]
            cache[name]=(np.mean([r["accuracy"] for r in runs]),sum(r["ms"] for r in runs))
        score,ms=cache[name]
        obs.append(float(score))
        seen.append(idx)
        history.append(dict(name=name,validation_accuracy=float(score),train_ms=float(ms)))
    return history[int(np.argmax(obs))]["name"],history


class Classifier:
    """Small supervised classifier for fixed length numeric and typed tabular inputs."""
    def __init__(self,method="gp",rule="plain",categorical=(),seeds=SEEDS):
        self.method=method
        self.rule=rule
        self.seeds=tuple(seeds)
        self.categorical=tuple(categorical)

    def fit(self,x,y,validation=None):
        a=np.asarray(x)
        labels,t=np.unique(np.asarray(y),return_inverse=True)
        if len(labels)<2 or len(t)!=len(a):
            raise ValueError("Invalid class labels or sample count")
        ix,jx=partition(t) if validation is None else tuple(map(np.asarray,validation))
        if not len(ix) or not len(jx) or len(set(ix)&set(jx)) or min(ix.min(),jx.min())<0 or max(ix.max(),jx.max())>=len(a):
            raise ValueError("Invalid or overlapping validation split")
        if set(t[ix])!=set(t):
            raise ValueError("Missing class in training")
        schema=learn(a[ix],self.categorical)
        d=prepare(encode(a[ix],schema),t[ix],encode(a[jx],schema),t[jx])
        op,path=search(d,self.method,self.rule,self.seeds)
        return self.refit(a,y,op,path)

    def refit(self,x,y,op,path):
        labels,t=np.unique(np.asarray(y),return_inverse=True)
        schema=learn(x,self.categorical)
        a=encode(x,schema)
        scaler=StandardScaler().fit(a)
        # No external test data enters the fitting or diagnostic calls.
        d=prepare(a,t,a[:1],t[:1])
        runs=[fit_once(d,"shallow",op,self.rule,seed) for seed in self.seeds]
        self.metadata=dict(activation=op,formula=FORMULAS[op],architecture="Linear-48/activation/Linear",
                           labels=labels.tolist(),schema=schema,method=self.method,rule=self.rule,
                           categorical=list(self.categorical),seeds=list(self.seeds),path=path,
                           refit_ms=sum(r[-1]["ms"] for r,_ in runs),steps=32,lr=.01)
        self.mean=scaler.mean_
        self.scale=scaler.scale_
        self.models=[net.eval() for _,net in runs]
        return self

    def predict_proba(self,x):
        a=encode(x,self.metadata["schema"])
        z=torch.tensor(np.clip((a-self.mean)/self.scale,-8,8),dtype=torch.float32)
        with torch.no_grad():
            return torch.stack([m(z).softmax(1) for m in self.models]).mean(0).numpy()

    def predict(self,x):
        return np.asarray(self.metadata["labels"])[self.predict_proba(x).argmax(1)]

    def save(self,path):
        weights={f"{i}_{name}":w.detach().numpy() for i,m in enumerate(self.models)
                 for name,w in m.state_dict().items()}
        np.savez_compressed(path,metadata=json.dumps(self.metadata,ensure_ascii=False),
                            mean=self.mean,scale=self.scale,**weights)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            info=json.loads(str(f["metadata"]))
            obj=cls(info["method"],info["rule"],info["categorical"],info["seeds"])
            obj.metadata=info
            obj.mean,obj.scale=f["mean"],f["scale"]
            obj.models=[]
            for i in range(len(obj.seeds)):
                m=Network(len(obj.mean),len(info["labels"]),info["activation"],"shallow")
                m.load_state_dict({name:torch.tensor(f[f"{i}_{name}"]) for name in m.state_dict()})
                obj.models.append(m.eval())
            return obj


def metrics(p,y):
    p=np.asarray(p,float)
    assert len(p)==len(y) and np.isfinite(p).all() and np.allclose(p.sum(1),1.,atol=1.e-5)
    return dict(accuracy=100*np.mean(p.argmax(1)==y),
                nll=-np.log(np.maximum(1.e-30,p[np.arange(len(y)),y])).mean(),
                brier=np.mean(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1)))
