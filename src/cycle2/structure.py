"""Limited structural search followed by an optional quadratic interaction test."""
from search import (np,pd,save,CACHE2,time,W,dot,BASE,press,score,accuracy,report,ci,OUT)
def select(k,y,policy='local'):
    losses={}
    def test(mask):
        if mask and mask not in losses and len(losses)<(1023 if policy=='full' else 48):
            losses[mask]=np.mean(press(dot(W[mask-1],k),y)**2)
    if policy=='full':
        for i in range(1,1024):test(i)
    else:
        for i in (BASE if policy=='prior' else BASE[:10]):test(int(i))
        test(33);test(1023)
        while len(losses)<48:
            best=min(losses,key=losses.get)
            for bit in range(10):test(best^(1<<bit))
            if best==min(losses,key=losses.get):break
    return min(losses,key=losses.get),len(losses)
def quadratic(k,l):
    a=.5*(k+k*k)
    b=.5*(l+l*l)
    mu=a.mean(0)
    g=a-mu-mu[:,None]+mu.mean()
    z=b-mu-b.mean(1,keepdims=True)+mu.mean()
    scale=max(1.e-12,g.trace()/len(k))
    return g/scale,z/scale
def rules(k,y):
    alt=quadratic(k,k)[0]
    return min([(np.mean(press(gram,y,a)**2),j,a) for j,gram in enumerate([k,alt])
                for a in (.1,.01,1.)])
def main():
    df=pd.read_csv(OUT/'search.csv')
    results=[]
    for r in df.itertuples():
        with np.load(CACHE2/(r.dataset+'.npz'),allow_pickle=False) as dat:
            k,l,Y,t=[dat[x] for x in ['k','l','Y','t']]
        out=dict(dataset=r.dataset,group=r.group,full=r.press,mix=r.mix,all=r.all)
        for policy in ('prior','local'):
            start=time.perf_counter()
            mask,n=select(k,Y,policy)
            out[policy+'_s']=time.perf_counter()-start
            out[policy+'_mask']=mask;out[policy+'_n']=n
            K=dot(W[mask-1],k);L=dot(W[mask-1],l)
            out[policy]=accuracy(score(K,L,Y),t)
        _,poly,alpha=rules(K,Y)
        if poly:K,L=quadratic(K,L)
        out.update(poly=poly,alpha=alpha,tuned=accuracy(score(K,L,Y,alpha),t))
        results.append(out)
    save(results,'structure')
    z=pd.DataFrame(results)
    report(z,'full mix all prior local tuned'.split(),'local')
    print(z[['local_n','prior_n']].mean(),z[['local_s','prior_s','poly']].sum())
if __name__=='__main__':main()
