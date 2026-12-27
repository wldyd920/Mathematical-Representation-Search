"""Stage 13 exploratory study: task difficulty versus relative operator effects."""
from tasks import np,pd,RES,CACHE,HERE,DEVELOPMENT,save,internal,origin,digest,time
from stats_mrs import contrast,cvfolds
from unknown import OPS,SEEDS,HIDDEN,predict,make,numbers,evaluate,artificial,path
from context import approx
from compose import units

LAND=CACHE/'landmark-v1'
LAND.mkdir(exist_ok=True)


def common(x,Y):
    z,idx=approx(x,Y)
    y=Y[idx]
    sim=y@y.T
    mask=~np.eye(len(z),dtype=bool)
    pos=(sim==1)&mask
    neg=(sim==0)&mask
    stats=[]
    for arr in (z,units(z)):
        u=arr.reshape(len(arr),-1)
        u=u-u.mean(0)
        g=u@u.T
        h=g.diagonal()
        d=np.maximum(0,h[:,None]+h[None,:]-2*g)
        d[~mask]=np.inf
        order=np.argsort(d,axis=1,kind='stable')
        for k in [1,3,5]:
            ns=order[:,:min(k,len(z)-1)]
            a=y[ns].mean(1)
            top=a==a.max(1,keepdims=True)
            prob=(y*top).sum(1)/top.sum(1)
            stats.extend([prob.mean(),np.mean((a*y).sum(1))])
        factor=max(d[mask].mean(),1.e-9)
        stats.append((d[neg].mean()-d[pos].mean())/factor if pos.any() and neg.any() else 0.)
        al=sim-sim.mean(0)-sim.mean(1)[:,None]+sim.mean()
        stats.append((g*al).sum()/max(1e-10,np.linalg.norm(g)*np.linalg.norm(al)))
    return np.asarray(stats)


def summary_features():
    out=[]
    for d in DEVELOPMENT:
        for s in SEEDS:
            f=LAND/(d+str(s)+'.npz')
            if not f.exists():
                x,Y,_,_,_=internal(d,s)
                with np.load(path(d,s),allow_pickle=False) as a:
                    assert digest(x)==a['xhash']
                ts=time.perf_counter()
                h=common(x,Y)
                spent=time.perf_counter()-ts
                np.savez(f,h=h,time=spent)
            with np.load(f,allow_pickle=False) as info:
                out.append(dict(dataset=d,group=origin(d),seed=s,seconds=float(info['time']),
                            **{f'h{i}':t for i,t in enumerate(info['h'])}))
    df=save(out,'13/landmarks')
    return df.filter(regex='^h[0-9]+$').to_numpy().reshape(len(DEVELOPMENT),2,-1)


def evaluation(tag,ds,d,h,op,H,y,res,pilots=None):
    groups=np.array([origin(t) for t in ds])
    U=np.concatenate([d,h],axis=-1)
    for fold,tr,te in cvfolds(groups):
        for k,hidden in H.items():
            known=np.setdiff1d(np.arange(len(op)),hidden)
            a=y[tr][:,:,known]
            z=y[te][:,:,hidden]
            ave=a.mean(-1)
            b0=predict(d[tr],d[te],ave,groups[tr])
            b1=predict(U[tr],U[te],ave,groups[tr])
            b2=predict(h[tr],h[te],ave,groups[tr])
            shift=a-ave[...,None]
            def tiling(v,shape):
                return np.broadcast_to(v,shape+(v.shape[-1],))
            m=tiling(op[known],a.shape)
            n=tiling(op[hidden],z.shape)
            offset=predict(m,n,shift,groups[tr])
            f,g=tiling(U[tr][:,:,None],a.shape),tiling(U[te][:,:,None],z.shape)
            v1=make(f,m)
            v2=make(g,n)
            cond=predict(v1,v2,shift,groups[tr])
            fit={'simple':b0[...,None]+offset,'common_only':np.broadcast_to(b1[...,None],z.shape),
                 'neighbors_only':np.broadcast_to(b2[...,None],z.shape),
                 'additive':b1[...,None]+offset,'interaction':b1[...,None]+cond,
                 'weak_interaction':b1[...,None]+.8*offset+.2*cond}
            if pilots is not None:
                v=np.log(np.maximum(1.e-6,pilots))
                p=v[tr][:,:,known,None]
                q=v[te][:,:,hidden,None]
                r=predict(np.concatenate([m,p],axis=-1),np.concatenate([n,q],axis=-1),shift,groups[tr])
                fit.update(landmark_pilot=b1[...,None]+r,base_pilot=b0[...,None]+r)
            for label,est in fit.items():
                evaluate(res,tag,label,ds,k,te,z,est,fold)


def main():
    x,score,approximate,pilot,delta,cov=numbers()
    h=summary_features()
    out=[]
    evaluation('single',DEVELOPMENT,x,h,OPS,HIDDEN,score,out,pilot)
    methods=pd.read_csv(HERE/'literature_operators.csv')
    data=pd.read_csv(RES/'13/literature.csv')
    op=methods.attributes.str.get_dummies(sep=' ').values.astype(float)
    H={k:b.index.to_numpy() for k,b in methods.groupby('group')}
    ix=data['index']
    y=data[methods.method].values[:,None,:]
    evaluation('paper',data.dataset.tolist(),x[ix].mean(1,keepdims=True),h[ix].mean(1,keepdims=True),op,H,y,out)
    df=save(out,'13/decomposition')
    m=df.groupby(['section','model','group'])[['mae','regret','bias']].mean().groupby(['section','model']).mean()
    print(save(m.reset_index(),'13/landmark_means').round(3).to_string(index=False))
    z=pd.read_csv(RES/'13/tasks.csv')
    tests=[]
    for (s,measure) in [(s,t) for s in ('paper','single') for t in ('mae','regret')]:
        w=pd.concat([df[df.section==s],z[z.section==s]]).pivot_table(index=['dataset','group'],columns='model',values=measure).reset_index()
        for a,b in [('data','common_only'),('data','additive'),('simple','additive'),
                   ('operator','additive'),('additive','interaction')]+(
                   [('joint','additive'),('pilot','landmark_pilot'),('additive','landmark_pilot')] if s=='single' else []):
            tests.append(dict(section=s,metric=measure,**contrast(w,a,b)))
    save(tests,'13/landmark_contrasts')


if __name__=='__main__':
    main()
