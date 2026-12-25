"""Shared representations. Test a distance, not the entire original paper."""
from common import np, errors, stats, write, SEEDS
from grammar import groups, trees, walk, numeric, PARTS, features
from scipy.spatial.distance import cdist
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def unit(z):
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-10)


def encode(s, v, seed, aligned, local=None):
    torch.manual_seed(seed)
    x, y = [torch.as_tensor(z,dtype=torch.float32) for z in (s,v)]
    net = nn.Sequential(nn.Linear(s.shape[-1],256),nn.SiLU(),nn.Linear(256,256))
    num = nn.Sequential(nn.Linear(v.shape[-1],128),nn.SiLU(),nn.Linear(128,256))
    opt = torch.optim.AdamW(list(net.parameters())+list(num.parameters()),lr=.002)
    def loss(a,b):
        h = F.normalize(a) @ F.normalize(b).T/.075
        idx = torch.arange(len(a))
        return .5*(F.cross_entropy(h,idx)+F.cross_entropy(h.T,idx))
    if local is not None:
        teachers = torch.as_tensor(local, dtype=torch.float32)
    for epoch in range(12):
        for idx in torch.randperm(7500).split(256):
            # Forms 0 and 1 only. Variant 2 is withheld even for training groups.
            a, b = net(x[idx,0]), net(x[idx,1])
            objective = loss(a,b)
            if aligned:
                objective = objective + .5*loss(a,num(y[idx]))
            if local is not None:
                # Local target: response of the two individual atoms, concatenated.
                objective = objective + .25*loss(b,num(teachers[idx]))
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
    with torch.no_grad():
        return net(x).double().numpy(), num(y).double().numpy()


def hyper(q,k,c,lorentz=False):
    # Same radial tangent vectors in two charts of curvature -c.
    def chart(z):
        d = np.linalg.norm(z,axis=1,keepdims=True)*np.sqrt(c)
        if lorentz:
            return np.cosh(d),np.sinh(d)*unit(z)
        u = np.tanh(d/2)*unit(z)
        return 1-(u*u).sum(1,keepdims=True),u
    r,u = chart(q)
    t,v = chart(k)
    argument = r @ t.T-u @ v.T if lorentz else 1+2*cdist(u,v,"sqeuclidean")/(r @ t.T)
    return np.arccosh(np.maximum(1.,argument))/np.sqrt(c)


def product(q,k,c):
    d = q.shape[1]//3
    a = cdist(q[:,:d],k[:,:d],"sqeuclidean")
    angle = np.arccos(np.clip(unit(q[:,d:2*d]) @ unit(k[:,d:2*d]).T,-1,1))
    return np.sqrt(a+angle**2+hyper(q[:,2*d:],k[:,2*d:],c)**2)


def hit(dist):
    target = np.diag(dist)[:,None]
    eq = np.isclose(dist,target,atol=1e-10,rtol=1e-10)
    return float(np.mean((~((dist<target) & ~eq).any(1))/eq.sum(1)))


def compare(seed,z,vz,r,rows):
    for dim in (16,32,64,128,256):
        x = z[:,:,:dim]
        x = x/np.sqrt(np.mean((x[:7500,:2]**2).sum(-1)))
        j = PARTS["valid"]
        q,k = x[j,1],x[j,0]
        cv = (.125,1.,4.)
        curv = max(cv,key=lambda c:hit(hyper(q,k,c)))
        mix = max(cv,key=lambda c:hit(product(q,k,c)))
        def fusion(j,query):
            target = unit(x[j,0])
            return cdist(unit(x[j,query]),target),cdist(unit(vz[j,:dim]),target)
        a,b = fusion(j,1)
        w = max((0.,.25,.5,.75,1.),key=lambda w:hit((1-w)*a+w*b))
        for name in ("id","ood"):
            j = PARTS[name]
            q,k = x[j,2],x[j,0]
            h = hyper(q,k,1)
            a,b = fusion(j,2)
            distances = dict(euclidean=cdist(q,k),poincare=h,lorentz=hyper(q,k,1,True),
                             disk_proxy=np.maximum(h+r[j,2,None]-r[j,0][None,:],0),
                             sphere=np.arccos(np.clip(unit(q) @ unit(k).T,-1,1)),
                             product=product(q,k,mix),tuned_hyper=hyper(q,k,curv),
                             fusion=(1-w)*a+w*b,numeric_to_structure=b)
            for label,dist in distances.items():
                rows.append(dict(seed=seed,dim=dim,metric=label,split=name,n=len(q),
                                 top1=hit(dist),curve=curv,product_curve=mix,numeric_weight=w))


def dag_task(ts):
    out = []
    for name in ("id","ood"):
        parents = [trio[0] for trio in ts[PARTS[name]]]
        child = [p[1] for p in parents]
        unique = list(dict.fromkeys(child))
        ids = {t:i for i,t in enumerate(unique)}
        positive = np.array([ids[t] for t in child])
        # Each parent has exactly one left addend in the candidate set.
        def rep(t):
            return sum(features(k,64) for k in walk(t))
        p,q = [np.stack([rep(t) for t in seq]) for seq in (parents,unique)]
        scale = np.max(np.linalg.norm(p,axis=1))
        h = hyper(q/scale,p/scale,1)
        rp,rq = [np.log([len(set(walk(t))) for t in seq])*.25 for seq in (parents,unique)]
        for metric,dist in dict(euclidean=cdist(q,p),poincare=h,
                                disk_proxy=np.maximum(h+rq[:,None]-rp[None,:],0)).items():
            target = dist[positive,np.arange(len(parents))]
            top = np.mean((dist.min(0)==target)/np.maximum(1,(dist==target).sum(0)))
            out.append(dict(split=name,metric=metric,candidates=len(unique),top1=top))
    write("dag",out)


def normalized(z):
    a = z[:7500]
    return (z-a.mean(0))/(a.std(0)+.1)


def behavior(rows):
    rng = np.random.default_rng(111)
    x,y = rng.uniform(-1,1,(2,64))
    probes = numeric(rows,x,y)
    a,b = np.meshgrid(np.linspace(-1,1,8),np.linspace(-1,1,8))
    surf = numeric(rows,a.ravel(),b.ravel())[:,0].reshape(-1,8,8)
    spectrum = np.fft.fft2(surf,norm="ortho").reshape(-1,64)
    views = dict(output64=probes[:,0],output21=probes[:,0,:21],
                 H1_63=probes[:,:3,:21].reshape(-1,63),
                 H2_60=probes[:,:,:10].reshape(-1,60),
                 fourier_abs64=abs(spectrum),grid64=surf.reshape(-1,64))
    out = []
    for domain,scale in [("inside",1.),("extended",1.35)]:
        xx,yy = rng.uniform(-scale,scale,(2,117))
        t = numeric(rows,xx,yy)[:,0]
        for method,v in views.items():
            x = np.c_[normalized(v),np.ones(len(v))]
            a = x[:7500]
            w = np.linalg.solve(a.T @ a+.01*np.eye(a.shape[1]),a.T @ t[:7500])
            for name in ("id","ood"):
                j = PARTS[name]
                out.append(dict(domain=domain,split=name,view=method,
                                **stats(errors(x[j] @ w,t[j]))))
    write("behavior",out)
    return normalized(views["H1_63"])


if __name__ == "__main__":
    rows = groups()
    ts = [trees(r) for r in rows]
    v = behavior(rows)
    dag_task(ts)
    s = np.array([[features(t) for t in trio] for trio in ts])
    radius = np.log([[len(set(walk(t))) for t in trio] for trio in ts])*.25
    train = s[:7500,:2].reshape(-1,s.shape[-1])
    s = (s-train.mean(0))/(train.std(0)+.2)
    ablate,geo = [],[]
    for seed in SEEDS:
        for aligned in (False,True):
            z,vz = encode(s,v,seed,aligned)
            for name in ("id","ood"):
                j = PARTS[name]
                for form in (1,2):
                    for label,emb in [("paths",s),("learned",z)]:
                        acc = hit(cdist(unit(emb[j,form]),unit(emb[j,0])))
                        ablate.append(dict(seed=seed,split=name,form=form,view=label,
                                           aligned=int(aligned),n=len(emb[j]),top1=acc))
            if aligned:
                compare(seed,z,vz,radius,geo)
            print(seed,aligned,ablate[-1],flush=True)
        write("alignment",ablate)
        write("geometry",geo)
