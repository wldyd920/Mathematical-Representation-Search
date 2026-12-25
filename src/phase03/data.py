"""Fixed input roles and partitions. No labels from an evaluation split go into fit()."""
from sources import CACHE, OUT, SERIES
import gzip
from zipfile import ZipFile
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split

SEEDS = (17,37,97)
TABLES = ("iris","wine","wdbc","car","credit","ttt","balance","banknote")
IMAGES = ("digits","mnist","fashion")
ROLES = dict(car=list(range(6)),credit=[0,3,4,5,6,8,9,11,12],ttt=list(range(9)))
KINDS = {**dict.fromkeys(TABLES,"table"),**dict.fromkeys(SERIES,"sequence"),
         **dict.fromkeys(IMAGES,"image")}


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False,lineterminator="\n")


def uci(name):
    with ZipFile(CACHE/(name+".zip")) as z:
        key = next(k for k in z.namelist() if k.lower().endswith((".data",".txt")) and
                   ("banknote" in k.lower() or k.lower().endswith(".data")) and "__" not in k)
        with z.open(key) as f:
            return pd.read_csv(f,header=None,na_values=["?"],skipinitialspace=True)


def raw_tab(name):
    sk = dict(iris=datasets.load_iris,wine=datasets.load_wine,wdbc=datasets.load_breast_cancer)
    if name in sk:
        x,y = sk[name](return_X_y=True)
        return pd.DataFrame(x), y
    a = uci(name)
    y = a.pop(0 if name=="balance" else a.columns[-1])
    a.columns = np.arange(a.shape[1])
    return a, np.unique(y,return_inverse=True)[1]


def table_fit(name,train,test,roles=True,recode=None):
    # Nominal values are unordered. Unknown categories map to an all-zero block.
    from sklearn.preprocessing import OneHotEncoder
    xa,xb = [],[]
    rng = np.random.default_rng(recode)
    for j in train.columns:
        if j in ROLES.get(name,[]):
            a,b = [d[j].fillna("__NA__").astype(str).to_numpy() for d in (train,test)]
            if recode is not None:
                lev = np.unique(a)
                perm = dict(zip(lev,rng.permutation(lev)))
                a,b = [np.array([perm.get(t,t) for t in z]) for z in (a,b)]
            enc = OneHotEncoder(handle_unknown="ignore",sparse_output=False)
            u = enc.fit_transform(a[:,None])
            v = enc.transform(b[:,None])
            if not roles:
                c = np.arange(u.shape[1],dtype=float)[:,None]+1
                u,v = u@c,v@c
        else:
            med = train[j].median()
            u,v = [d[j].fillna(med).to_numpy(float)[:,None] for d in (train,test)]
        xa.append(u)
        xb.append(v)
    return np.hstack(xa),np.hstack(xb)


def series(name,split):
    p = CACHE/(name+"_"+split+".ts")
    rows = p.read_text(encoding="latin1").lower().split("@data")[-1].strip().splitlines()
    rows = [x.rsplit(":",1) for x in rows if x.strip() and not x.startswith("#")]
    return np.stack([np.fromstring(x,sep=",") for x,_ in rows]),np.array([y.strip() for _,y in rows])


def images(name):
    if name=="mnist":
        with np.load(CACHE/"mnist.npz",allow_pickle=False) as f:
            return f["x_train"],f["y_train"],f["x_test"],f["y_test"]
    def read(prefix,kind,skip):
        with gzip.open(CACHE/(prefix+"-"+kind+".gz")) as fp:
            return np.frombuffer(fp.read(),np.uint8,offset=skip)
    def part(prefix):
        x = read(prefix,"images-idx3-ubyte",16)
        y = read(prefix,"labels-idx1-ubyte",8)
        return x.reshape(len(y),28,28),y
    return (*part("train"),*part("t10k"))


@dataclass
class Fold:
    name: str
    seed: int
    source: object
    y: np.ndarray
    target: object
    labels: np.ndarray

    def inputs(self,ix=None,jx=None,**kw):
        if ix is None:
            a,b = self.source,self.target
        else:
            if KINDS[self.name]=="table":
                a,b = self.source.iloc[ix],self.source.iloc[jx]
            else:
                a,b = self.source[ix],self.source[jx]
        if KINDS[self.name]=="table":
            return table_fit(self.name,a,b,**kw)
        return a,b


def folds():
    for name in TABLES+("digits",):
        if name=="digits":
            a,y = datasets.load_digits(return_X_y=True)
            a = a/16
        else:
            a,y = raw_tab(name)
        for seed in SEEDS:
            u,v,s,t = train_test_split(a,y,test_size=.3,stratify=y,random_state=seed)
            yield Fold(name,seed,u,s,v,t)
    for name in SERIES:
        x,y = series(name,"TRAIN")
        v,t = series(name,"TEST")
        names,labels = np.unique(y,return_inverse=True)
        assert set(t)==set(names)
        yield Fold(name,17,x,labels,v,np.searchsorted(names,t))
    for name in ("mnist","fashion"):
        x,y,v,t = images(name)
        def sub(u,g,n):
            ix,_ = train_test_split(np.arange(len(g)),train_size=n,stratify=g,random_state=17)
            return u[ix].reshape(n,-1).astype(float)/255,g[ix].astype(int)
        yield Fold(name,17,*sub(x,y,6000),*sub(v,t,2000))
