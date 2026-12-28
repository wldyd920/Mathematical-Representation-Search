"""Typed acyclic graphs and shared attention. No task labels are encoded."""
from dataclasses import dataclass
from collections import Counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

TOKENS = ('pad x a b s p z sum out diff smooth norm raw spectrum trend channel '
          'interval autocorr cov gradient log abs square pool maximum minimum median '
          'random_conv transform angle cosine window flatten scale stack add product '
          'mean std hist project tree svm linear boost rbf bin count merge head '
          'roll fft conv inc root wave shape energy rank softmat mix distance '
          'length power rms first last relu weight bias sparse add_bias sigmoid '
          'sub slope softmax class sqdist pad0').split()
assert len(set(TOKENS))==len(TOKENS)
IDX = {x:i for i,x in enumerate(TOKENS)}
NUM = 10


class Graph:
    def __init__(self):
        self.nodes=[]
        self.parents=[]
        self.info=[]
        self.ordered=[]
    def add(self,name,inputs=(),info=(),ordered=False):
        i=len(self.nodes)
        if any(p<0 or p>=i for p in inputs) or len(info)>NUM-4:
            raise ValueError("invalid dimensions or forward reference")
        self.nodes.append(IDX[name])
        self.parents.append(list(inputs))
        self.ordered.append(ordered)
        self.info.append(list(info))
        return i

    def encode(self):
        """Relative codes from query node i to key j. Node order is not a feature."""
        n=len(self.nodes)
        if not n:
            raise ValueError("empty graph")
        depth=np.zeros(n,dtype=int)
        height=np.zeros(n,dtype=int)
        features=np.zeros((n,NUM),dtype=np.float32)
        anc=np.zeros((n,n),dtype=bool)
        rel=np.zeros((n,n),dtype=np.int64)
        for i,ps in enumerate(self.parents):
            if ps:
                depth[i]=1+max(depth[j] for j in ps)
            features[i,0]=len(ps)/4
            features[i,4:4+len(self.info[i])]=self.info[i]
            for k,j in enumerate(ps):
                anc[i,j]=True
                anc[i]|=anc[j]
                # Ordered arguments and repeated operands are distinct from a set.
                features[j,1]+=.25
                rel[i,j]=6+min(k,2) if self.ordered[i] else 1
                rel[j,i]=9+min(k,2) if self.ordered[i] else 2
        for i in reversed(range(n)):
            for j in self.parents[i]:
                height[j]=max(height[j],1+height[i])
        features[:,2]=depth/8
        features[:,3]=height/8
        rel[anc & (rel==0)] = 3
        rel[anc.T & (rel==0)] = 4
        np.fill_diagonal(rel,5)
        return np.array(self.nodes),features,rel


def cell_graph(code):
    g=Graph()
    states=[g.add('x')]
    i=0
    for dest in (1,2,3):
        args=[]
        for j in range(dest):
            token=code[i]
            # A zero operator does not pass the input to the receiving node.
            op=g.add(token,[states[j]] if token!='z' else [])
            if token!='z':
                args.append(op)
            i+=1
        states.append(g.add('out' if dest==3 else 'sum',args))
    return g


def pack(graphs,device='cpu'):
    n=len(graphs)
    width=max(len(g.nodes) for g in graphs)
    tok=np.zeros((n,width),dtype=np.int64)
    meta=np.zeros((n,width,NUM),np.float32)
    edges=np.zeros((n,width,width),np.int64)
    for i,g in enumerate(graphs):
        k=len(g.nodes)
        tok[i,:k],meta[i,:k],edges[i,:k,:k]=g.encode()
    return tuple(torch.as_tensor(a,device=device) for a in (tok,meta,edges))


def index(data,i):
    return tuple(x[i] for x in data)


class AttnBlock(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        assert width%heads==0
        self.heads=heads
        self.pre=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.rel=nn.Embedding(12,heads)
        self.dest=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),
                              nn.GELU(),nn.Linear(2*width,width))
    def forward(self,x,edges,pad):
        b,n,d=x.shape
        q,k,v=self.qkv(self.pre(x)).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        att=(q@k.transpose(-2,-1))*(q.shape[-1]**-.5)
        att=att+self.rel(edges).permute(0,3,1,2)
        att=att.masked_fill(pad[:,None,None,:],-1e4).softmax(dim=-1)
        y=x+self.dest((att@v).transpose(1,2).reshape(b,n,d))
        return y+self.ff(y)


class Encoder(nn.Module):
    """Identical trainable shapes for set, adjacency-only, and full DAG views."""
    def __init__(self,view='dag',width=32,layers=2):
        super().__init__()
        self.view=view
        self.ids=nn.Embedding(len(TOKENS),width,padding_idx=0)
        self.info=nn.Linear(NUM,width,bias=False)
        self.blocks=nn.ModuleList(AttnBlock(width,4) for _ in range(layers))
        self.norm=nn.LayerNorm(width)
    def forward(self,tok,info,edges,return_nodes=False):
        pad=tok==0
        if self.view=='set':
            info=torch.cat((torch.zeros_like(info[:,:,:4]),info[:,:,4:]),-1)
            edges=5*(edges==5).long()
        if self.view=='adj':
            info=torch.cat((info[:,:,:2],torch.zeros_like(info[:,:,2:4]),info[:,:,4:]),-1)
            edges=torch.where((edges==3)|(edges==4),0,edges)
        x=self.ids(tok)+self.info(info)
        for block in self.blocks:
            x=block(x,edges,pad)
        x=self.norm(x).masked_fill(pad[:,:,None],0)
        pooled=x.sum(1)/(~pad).sum(1,keepdim=True)
        if return_nodes:
            return pooled,x
        return pooled


def hyper2(u,v):
    # Exp at origin with tangent convention such that local distance is Euclidean.
    def exp0(t):
        r=t.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        return t*(torch.tanh(.5*r)/r)
    a,b=exp0(u),exp0(v)
    den=(1-a.square().sum(-1))*(1-b.square().sum(-1))
    arg=(a-b).norm(dim=-1)/den.clamp_min(1.e-10).sqrt()
    return (2*torch.asinh(arg)).square()


def distances(u,v,geometry):
    a,b=u[:,None,:],v[None,:,:]
    if geometry=='poincare':
        d=hyper2(a,b)
    elif geometry=='product':
        m=u.size(-1)//2
        d=(a[:,:,:m]-b[:,:,:m]).square().sum(-1)+hyper2(a[:,:,m:],b[:,:,m:])
    elif geometry=='euclid':
        d=(a-b).square().sum(-1)
    else:
        raise ValueError(geometry)
    return torch.sqrt(d+1.e-8)


class Centers(nn.Module):
    def __init__(self,width=32,geometry='euclid',n=24):
        super().__init__()
        self.geometry=geometry
        self.project=nn.Linear(width,16)
        self.center=nn.Parameter(torch.randn(n,16)*.22)
        self.layer=nn.LayerNorm(n)
    def forward(self,h):
        v=.85*torch.tanh(self.project(h))
        c=.85*torch.tanh(self.center)
        return self.layer(distances(v,c,self.geometry))


class CellPredictor(nn.Module):
    def __init__(self,view='dag',geometry='euclid'):
        super().__init__()
        self.enc=Encoder(view)
        self.centers=Centers(geometry=geometry)
        self.readout=nn.Linear(24,3)
    def forward(self,*data):
        return self.readout(self.centers(self.enc(*data)))
