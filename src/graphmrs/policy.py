"""Autoregressive typed DAG generator over a finite, exactly normalizable grammar."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from predictor import material,Context,WIDTH,Forecast,initialize
from programs import Program,all_programs,panels
from shared import WORK,seedof,save,table

UNIVERSE=all_programs()
INDEX={p:i for i,p in enumerate(UNIVERSE)}
KNOWN=[INDEX[p] for p in panels()[0]]
CODES=[p.code for p in UNIVERSE]
TOPK=16
REPEATS=(2311,2312,2313)


class Generator(nn.Module):
    """Normalized chain p(a|x) p(b|a,x) p(join|a,b,x) p(head|a,b,join,x)."""
    def __init__(self,blind=False):
        super().__init__()
        self.context=Context()
        self.blind=blind
        self.first=nn.Linear(WIDTH,16)
        self.path=nn.Embedding(17,WIDTH)
        self.pick=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,17))
        self.merge=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,2))
        self.etype=nn.Embedding(3,WIDTH)
        self.final=nn.Sequential(nn.Linear(3*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,4))
        # Only legal second branches: stop (16), or a path with larger ID.
        val=torch.arange(17)[None,:]>torch.arange(16)[:,None]
        self.register_buffer('allowed',val)
        self.register_buffer('aa',torch.tensor([p.a for p in UNIVERSE[::4]]))
        self.register_buffer('bb',torch.tensor([p.b if p.b>=0 else 16 for p in UNIVERSE[::4]]))
        self.register_buffer('jj',torch.tensor([p.join for p in UNIVERSE[::4]]))
    def forward(self,x):
        ctx=self.context(x).mean(1)
        if self.blind:
            ctx=ctx*0.
        la=self.first(ctx).log_softmax(-1)
        n=len(x)
        h=ctx[:,None,:]
        head=self.path.weight[:16][None].expand(n,-1,-1)
        lb=self.pick(torch.cat([h.expand_as(head),head],-1))
        lb=lb.masked_fill(~self.allowed,-torch.inf).log_softmax(-1)
        # Each group of four consecutive programs shares an identical graph prefix.
        emb=self.path(self.aa)+self.path(self.bb)
        out=emb[None].expand(n,-1,-1)
        features=torch.cat([h.expand_as(out),out],-1)
        lj=self.merge(features).log_softmax(-1)
        j=(self.jj-1).clamp_min(0)
        lj=lj.gather(2,j[None,:,None].expand(n,-1,-1)).squeeze(-1)*(self.jj!=0)
        z=torch.cat([features,self.etype(self.jj)[None].expand(n,-1,-1)],-1)
        lh=self.final(z).log_softmax(-1)
        base=la[:,self.aa]+lb[:,self.aa,self.bb]+lj
        return (base[:,:,None]+lh).flatten(1)
    def probabilities(self,z):
        with torch.no_grad():
            x=torch.as_tensor(np.asarray(z),dtype=torch.float32).reshape(-1,47)
            q=self(x).double().exp()
            assert torch.isfinite(q).all() and torch.allclose(q.sum(1),torch.ones(len(x),dtype=torch.float64),
                                                              atol=2.e-6)
            return q.numpy()


def objective(q,accuracy):
    # Conditional likelihood on the programs that have actually been fitted.
    w=(accuracy/.06).softmax(-1)
    ce=-(w*q[:,KNOWN].log_softmax(-1)).sum(1).mean()
    logu=np.log(len(UNIVERSE))
    reg=(q.exp()*(q+logu)).sum(-1).mean()
    return ce+.07*reg


def train_generator(train,blind=False,epochs=100):
    torch.manual_seed(2310)
    x,y,_=material()
    x,y=x[train],y[train,:96,0]
    net=Generator(blind)
    net.context.fit_scale(x)
    opt=torch.optim.AdamW(net.parameters(),.004,weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0005)
    for step in range(epochs):
        z=net(x)
        loss=objective(z,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        sched.step()
    net.probabilities(x)
    return net.eval()


def proposals(probs,seed,k=TOPK):
    """Common Gumbels for fair, without-replacement counterfactual comparisons."""
    assert np.all(np.isfinite(probs)) and np.min(probs)>=0
    g=np.random.default_rng(seed).gumbel(size=len(probs))
    logits=np.log(.8*probs/probs.sum()+.2/len(probs))+g
    return np.argsort(-logits,kind="stable")[:k]


def best_fixed(train):
    _,y,ps=material()
    return INDEX[ps[int(y[train,:96,0].mean(0).argmax())]]


def start_state(train):
    return initialize(train),train_generator(train),best_fixed(train)
