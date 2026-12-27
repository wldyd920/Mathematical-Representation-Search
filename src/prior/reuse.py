"""Export a fitted ranker as numeric arrays. No pickle, raw training signal or per-case labels."""
from inputs import OUT,np,pd,time,save,CACHE,sys
from evaluate_prior import EXCLUDE,Prior
from library import NAMES
from learn import design

def export(model,path):
    trees=[e.tree_ for e in model.model.estimators_]
    offsets=np.cumsum([0]+[t.node_count for t in trees[:-1]],dtype=np.int32)
    def children(side):
        return np.concatenate([getattr(t,side)+i for t,i in zip(trees,offsets)]).astype(np.int32)
    np.savez_compressed(path,version=np.array([1]),names=np.array(NAMES),fixed=model.fixed,
        sources=np.array(model.sources),offset=offsets,left=children('children_left'),right=children('children_right'),
        feature=np.concatenate([t.feature for t in trees]).astype(np.int32),
        threshold=np.concatenate([t.threshold for t in trees]),
        value=np.concatenate([t.value[:,0,0] for t in trees]))

class StoredPrior(Prior):
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:
            if z['version'].item()!=1 or list(z['names'])!=list(NAMES):
                raise ValueError('Incompatible operator inventory')
            for name in ('fixed','offset','left','right','feature','threshold','value'):
                setattr(self,name,z[name])
            self.sources=z['sources'].tolist()
        self.model=self

    def predict(self,x):
        x=np.asarray(x,dtype=np.float32)
        node=np.broadcast_to(self.offset,(len(x),len(self.offset))).copy()
        for _ in range(128):
            i,j=np.where(self.feature[node]>=0)
            if len(i)==0:return self.value[node].mean(axis=1)
            u=node[i,j]
            keep=x[i,self.feature[u]]<=self.threshold[u]
            node[i,j]=np.where(keep,self.left[u],self.right[u])
        raise ValueError('Unexpected tree depth')

def verify():
    x=design(pd.read_csv(OUT/'history.csv'))
    out=CACHE/'mrs-prior-11k.npz'
    rows=[]
    for i in range(5):
        start=time.perf_counter()
        m=Prior(EXCLUDE)
        mid=time.perf_counter()
        export(m,out)
        after=time.perf_counter()
        r=StoredPrior(out)
        end=time.perf_counter()
        assert m.sources==r.sources
        have=m.model.predict(x)
        restored=r.predict(x)
        err=np.max(abs(have-restored))
        assert err<1.e-12
        def order(values):return np.argsort(-values.reshape(-1,len(NAMES)),axis=1,kind='stable')
        np.testing.assert_array_equal(order(have),order(restored))
        rows.append(dict(rep=i,build_s=mid-start,export_s=after-mid,load_s=end-after,
                         file_bytes=out.stat().st_size,points=len(x),max_error=err))
    save(rows,'reuse')
    stats=pd.DataFrame(rows).median()
    print(stats.to_string())
    print('build / load',stats.build_s/stats.load_s)
if __name__=='__main__':verify()
