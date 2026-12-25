"""Exactly paired inputs with opposite target directions, not extra benchmarks."""
from data import np, save, pd
from representation import transform,signal


def pairs(n,seed,scale):
    rng = np.random.default_rng(seed)
    a,b = np.tile([[-1,-1],[-1,1],[1,-1],[1,1]],(n//4,1)).T
    def noise(width):
        return scale*rng.normal(size=(n,width))
    table = np.c_[a*(1+.65*b),noise(3)] + np.c_[noise(1),np.zeros((n,3))]
    yield "size","table",table,(a,b),("raw","absolute")
    pair = np.c_[a,b,np.zeros((n,2))]+noise(4)
    yield "product","table",pair,(a,a*b),("raw","pair_product")
    time = np.arange(32)
    series = a[:,None]*np.cos(np.pi*time/16)+b[:,None]*(-1.)**time + noise(32)
    yield "frequency","sequence",series,(a,b),("smooth5","difference")
    cols = (-1.)**np.arange(8)
    image = (a[:,None,None]*cols[None,None,:]+b[:,None,None]*cols[None,:,None])
    yield "axis","image",image.reshape(n,-1)+noise(64),(a,b),("dx","dy")


def run():
    for n in (32,128,512):
        for scale in (.4,1.,2.):
            for seed in range(40):
                rng = np.random.default_rng(seed+930)
                for case,kind,x,labels,names in pairs(n,seed,scale):
                    # Both tasks use the same arrays; opposite expected directions.
                    options = {k:z for k,z,_ in transform(kind,x,x[:1]) if k in names}
                    for control in (False,True):
                        order = rng.permutation(n) if control else np.arange(n)
                        margins = []
                        for i,y in enumerate(labels):
                            q = [signal(options[k],y[order])[0] for k in names]
                            margins.append(q[i]-q[1-i])
                        yield dict(case=case,n=n,noise=scale,seed=seed,shuffled=int(control),
                                   first=names[0],second=names[1],margin1=margins[0],margin2=margins[1],
                                   hit=((margins[0]>=0)+(int(margins[1]>0)))/2.,
                                   both=int(margins[0]>=0 and margins[1]>0),unlabelled=.5)


if __name__=="__main__":
    result = pd.DataFrame(run())
    save("controls",result)
    save("paired",result.groupby(["case","n","noise","shuffled"],as_index=False)[
        ["hit","both","unlabelled"]].mean())
