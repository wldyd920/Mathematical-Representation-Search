"""Post-hoc study. Hold out 750 more expressions before fitting later variants."""
from geometry import np, write, SEEDS, encode, groups, trees, PARTS, numeric, normalized
from geometry import unit, hit, cdist, features, torch, F
from grammar import binary, atom, ATOMS
from itertools import product


def commutative(t):
    if not binary(t):
        return t
    a,b = sorted((commutative(t[1]),commutative(t[2])),key=repr)
    return (t[0],a,b)


def calibration(z,v,seed):
    # Train a query-dependent mix of tangent hyperbolic, spherical and numerical scores.
    # Optimize log curvature and gate parameters on validation only.
    a = torch.tensor(z[PARTS["valid"]],dtype=torch.float32)
    n = torch.tensor(v[PARTS["valid"]],dtype=torch.float32)
    log_c = torch.tensor(0.,requires_grad=True)
    w = torch.zeros((3,3),requires_grad=True)
    opt = torch.optim.Adam([log_c,w],lr=.05)
    gen = torch.Generator().manual_seed(seed)
    def scores(x,y,k):
        dots = F.normalize(x) @ F.normalize(k).T
        aux = F.normalize(y) @ F.normalize(k).T
        angle = torch.acos(dots.clamp(-.999999,.999999))
        t = torch.exp(.5*log_c)
        r,s = t*x.norm(dim=1)[:,None], t*k.norm(dim=1)[None,:]
        h = torch.acosh((torch.cosh(r)*torch.cosh(s)-dots*torch.sinh(r)*torch.sinh(s)).clamp_min(1.000001))/t
        agree = F.cosine_similarity(x,y)
        context = torch.stack([torch.ones_like(agree),agree,x.norm(dim=1)],1)
        gate = (context @ w).softmax(1)
        return (gate[:,:,None]*torch.stack([angle,h,torch.acos(aux.clamp(-.999999,.999999))],1)).sum(1),gate
    for _ in range(120):
        ix = torch.randperm(len(a),generator=gen)[:128]
        d,_ = scores(a[ix,1],n[ix],a[ix,0])
        loss = F.cross_entropy(-d/.04,torch.arange(len(d)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        log_c.data.clamp_(-4.,1.4)
    def evaluate(j):
        with torch.no_grad():
            test,num = [torch.as_tensor(u[j],dtype=torch.float32) for u in (z,v)]
            d,g = scores(test[:,2],num,test[:,0])
            return hit(d.numpy()),log_c.exp().item(),*g.mean(0).tolist()
    return evaluate


def run():
    base = groups()
    old = set(map(tuple,base))
    pool = np.array([row for row in product(range(26),range(26),range(1,5),range(1,5),range(1,5))
                     if max(row[:2])>=21 and row not in old])
    extra = np.random.default_rng(4099).permutation(pool)[:750]
    data = np.vstack([base,extra])
    ts = [trees(r) for r in data]
    s = np.array([[features(commutative(t)) for t in trio] for trio in ts])
    t = s[:7500,:2].reshape(-1,s.shape[-1])
    s = (s-t.mean(0))/(t.std(0)+.2)
    x,y = np.random.default_rng(111).uniform(-1,1,(2,64))
    v = normalized(numeric(data,x,y)[:,:3,:21].reshape(-1,63))
    # U, V and their product are computed from each expression's own atoms.
    def atoms(idx):
        return np.array([atom((name,w,"x"),x[:21],x[:21]) for name,w in ATOMS])[idx]
    u,q = atoms(data[:,0]),atoms(data[:,1])
    local = normalized(np.hstack((u,q,u*q)))
    rows = []
    for seed in SEEDS:
        for variant in ("commute","commute_local"):
            joint = variant=="commute_local"
            z,nz = encode(s,v,seed,joint,local if joint else None)
            z = z/np.sqrt(np.mean((z[:7500,:2]**2).sum(-1)))
            gate = calibration(z,nz,seed) if joint else None
            for name,j in [("id",PARTS["id"]),("ood",PARTS["ood"]),("replica",slice(10000,None))]:
                def score(emb):
                    return hit(cdist(unit(emb[j,2]),unit(emb[j,0])))
                gated,c,p1,p2,p3 = gate(j) if joint else [""]*5
                rows.append(dict(seed=seed,model=variant,split=name,paths=score(s),learned=score(z),
                                 gated=gated,abs_curvature=c,sphere=p1,hyper=p2,numeric=p3))
            print(rows[-1],flush=True)
        write("invariance",rows)


if __name__ == "__main__":
    run()
