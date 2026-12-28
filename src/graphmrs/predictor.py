"""Data-conditioned graph predictor, offline fit and shared scoring for search."""
from shared import WORK,OUT,table,save,np,pd,seedof
from programs import panels,all_programs,Program
from graph import Encoder, Graph, pack, torch, nn, F
from data22 import order22,fold22
import time

WIDTH=32
SLICES=((0,9),(9,17),(17,29),(29,35),(35,47))
INIT=2209


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(47))
        self.register_buffer('sd',torch.ones(47))
        self.parts=nn.ModuleList(nn.Sequential(nn.Linear(b-a,WIDTH),nn.GELU(),nn.Linear(WIDTH,WIDTH))
                                 for a,b in SLICES)
    def fit_scale(self,x):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(.001))
    def forward(self,x):
        z=((x-self.mu)/self.sd).clamp(-5,5)
        return torch.stack([block(z[:,a:b]) for (a,b),block in zip(SLICES,self.parts)],dim=1)


class Forecast(nn.Module):
    def __init__(self,mode='dag'):
        super().__init__()
        self.mode=mode
        self.context=Context()
        self.enc=Encoder('set' if mode=='set' else 'dag')
        self.query=nn.Linear(WIDTH,WIDTH)
        self.key=nn.Linear(WIDTH,WIDTH)
        self.value=nn.Linear(WIDTH,WIDTH)
        self.head=nn.Sequential(nn.Linear(WIDTH*4,64),nn.GELU(),nn.Linear(64,32),
                                nn.GELU(),nn.Linear(32,4))
    def forward(self,x,g):
        # Output axes are task, program, response. No observed trial values in x or g.
        ds=self.context(x)
        if self.mode=='blind':
            ds=ds*0
        h=self.enc(*g)
        attention=(self.query(h)[None]@self.key(ds).transpose(1,2))/(WIDTH**.5)
        match=attention.softmax(-1)@self.value(ds)
        pooled=ds.mean(1)[:,None,:].expand_as(match)
        q=h[None].expand_as(match)
        v=self.head(torch.cat([q,match,pooled,match*q],-1))
        # The unrestricted rank score is separate from estimated accuracy.
        return torch.stack([v[...,0].sigmoid(),v[...,1],v[...,2]-3.2,v[...,3]+11.],-1)


def objective(out,target,rank=True,weights=None):
    a,r,t,m=out.unbind(-1)
    y=target[...,0]
    acc=F.smooth_l1_loss(a,y,reduction='none',beta=.06)
    time_loss=F.smooth_l1_loss(t,target[...,1],reduction='none')
    size_loss=F.smooth_l1_loss(m,target[...,2],reduction='none')
    loss=4*acc+.07*time_loss+.03*size_loss
    if weights is not None:
        loss=loss*weights
    total=loss.mean()
    if rank:
        diff=y[:,:,None]-y[:,None,:]
        gap=r[:,:,None]-r[:,None,:]
        valid=diff.abs().mul(10.).clamp(max=1.)
        total=total+.55*(F.softplus(-gap*diff.sign())*valid).sum()/valid.sum().clamp_min(1.)
    return total


def coarse_graph(name):
    # Only operations known at family level. Do not invent hidden run parameters.
    paths={
        'MRHydra':(['random_conv','scale'],['random_conv','sparse']),
        'ROCKET':(['random_conv','pool','scale'],),
        'Arsenal':(['random_conv','pool','scale','linear'],),
        'QUANT':(['diff','interval'],['spectrum','interval'],['interval']),
        'RDST':(['shape','distance','pool','scale'],),
        'Summary':(['mean'],['std'],['minimum'],['maximum'],['median']),
        'Catch22':(['channel','pool'],),
        'FreshPRINCE':(['channel','pool','project'],),
        'HC2':(['shape'],['random_conv'],['interval'],['hist']),
        'STSF':(['interval'],['diff','interval'],['spectrum','interval'])
    }[name]
    g=Graph()
    g.add('x')
    branches=[]
    for path in paths:
        a=0
        for op in path:
            a=g.add(op,[a])
        branches.append(a)
    root=g.add('stack',branches) if len(paths)>1 else branches[0]
    end=('linear' if name in ['MRHydra','ROCKET','RDST'] else
         'merge' if name in ['Arsenal','HC2'] else 'tree')
    g.add(end,[root])
    return g


def material():
    df=table('22/measurements')
    z=table('22/context').set_index('dataset').loc[order22()].values
    assert z.shape==(50,47)
    ps=sum(panels(),[])
    codes=[p.code for p in ps]
    y=np.stack([df.pivot(index='dataset',columns='program',values=k).loc[
            order22(),codes].values for k in ['accuracy','fit','feature_bytes']],axis=-1)
    y[...,1:]=np.log(np.maximum(1.e-6,y[...,1:]))
    return torch.Tensor(z),torch.Tensor(y),ps


def paper_data(train,device):
    d=table("20/auxiliary")
    assignments=table("20/sources")
    key=assignments.set_index("dataset").source.to_dict()
    sources=[key[order22()[i]] for i in train]
    frame=d.pivot_table(index='source',columns='method',values='accuracy',aggfunc='mean')
    frame=frame.reindex(sources)
    aux=torch.tensor(frame.to_numpy(),dtype=torch.float32,device=device)
    gs=pack([coarse_graph(name) for name in frame],device)
    return gs,aux


def initialize(train,mode='dag',device='cpu',seed=INIT,epochs=110,encoder_state=None):
    torch.manual_seed(seed)
    x,y,ps=material()
    x,y=x[train].to(device),y[train,:96].to(device)
    g=pack([p.graph() for p in ps[:96]],device)
    model=Forecast(mode).to(device)
    model.context.fit_scale(x)
    if encoder_state is not None:
        assert mode in ('dag','regression')
        model.enc.load_state_dict(encoder_state)
    if mode=='cell_init':
        file=WORK/'fit21'/'dag_0_2101.pt'
        state=torch.load(file,map_location='cpu',weights_only=True)
        model.enc.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith("enc.")})
    if mode=='paper':
        aux,labels=paper_data(train,device)
        mask=torch.isfinite(labels)
    opt=torch.optim.AdamW(model.parameters(),lr=.0035,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0003)
    model.train()
    for step in range(epochs):
        score=objective(model(x,g),y,rank=mode!='regression')
        if mode=='paper':
            auxpred=model(x,aux)[...,0]
            score=score+1.2*F.smooth_l1_loss(auxpred[mask],labels[mask],beta=.06)
        opt.zero_grad(set_to_none=True)
        score.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        sched.step()
    if not torch.isfinite(score):
        raise ValueError("predictor divergence")
    return model.eval()


def predict(model,x,ps):
    with torch.no_grad():
        data=torch.as_tensor(np.asarray(x),dtype=torch.float32).reshape(-1,47)
        out=model(data,pack([p.graph() for p in ps])).numpy()
    if model.mode=='regression':
        out[:,:,1]=out[:,:,0]
    return out
