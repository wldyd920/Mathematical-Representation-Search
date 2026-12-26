from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/phase05"))
from bench import read,save,np,pd,torch,nn,F,SEEDS,OPS,source,split,tasks,time
from predict import SIG,NAMES,bootstrap

ACTS=("relu","sin","tanh","softplus")
ARCH=("shallow","stack","skip")


class Network(nn.Module):
    def __init__(self,d,c,act,arch):
        super().__init__()
        assert arch in ARCH
        self.first=nn.Linear(d,48)
        self.last=nn.Linear(48,c)
        self.middle=None if arch=="shallow" else nn.Linear(48,48)
        self.act=OPS[act]
        self.arch=arch

    def forward(self,x):
        h=self.act(self.first(x))
        if self.middle is not None:
            g=self.act(self.middle(h))
            h=g+h if self.arch=="skip" else g
        return self.last(h)


def train_net(d,arch,act,seed,steps=32):
    x,y,v,t=d
    torch.manual_seed(seed)
    m=Network(x.shape[1],int(y.max())+1,act,arch)
    opt=torch.optim.Adam(m.parameters(),lr=.01)
    started=time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x),y)
        loss.backward()
        opt.step()
    ms=(time.perf_counter()-started)*1000
    assert np.isfinite(loss.item())
    with torch.no_grad():
        accuracy=100*(m(v).argmax(1)==t).double().mean().item()
    return accuracy,ms,sum(p.numel() for p in m.parameters())


def gather():
    trials=[]
    t=read("05","trials").query("steps==32")
    tiny=(torch.randn(24,2),torch.arange(24)%2)
    train_net(tiny+tiny,"stack","relu",0)
    for i,f in enumerate(tasks()):
        d=split(f)
        for seed in SEEDS:
            order=[(a,b) for a in ARCH for b in ACTS]
            np.random.default_rng(seed+97*i).shuffle(order)
            for a,b in order:
                if a=="shallow":
                    r=t[(t.dataset==f.name)&(t.activation==b)&(t.seed==seed)].iloc[0]
                    score,ms=r.accuracy,r.ms
                    n=48*(1+d[0].shape[1])+49*(1+int(d[1].max()))
                else:
                    score,ms,n=train_net(d,a,b,seed)
                trials.append(dict(dataset=f.name,arch=a,act=b,seed=seed,accuracy=score,
                                   ms=ms,parameters=n,weight_kib=n/256))
        print(i+1,f.name,flush=True)
    save("07","trials",trials)


if __name__=="__main__":
    gather()
