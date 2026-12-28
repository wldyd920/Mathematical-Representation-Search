"""Regression check for batch-dependent numerical error at zero-lag covariance."""
from shared import np,save
from execute import Block,measure,warm,view,zscore,compact
from threadpoolctl import threadpool_limits


def run():
    warm()
    rows=[]
    for case,(c,t) in enumerate([(3,32),(1,21),(5,127),(9,144),(12,256),(24,512),(3,24),(10,23)]):
        rng=np.random.default_rng(2525+case)
        x=rng.normal(size=(40,c,t)).astype('f4')
        q=rng.normal(size=(9,c,t)).astype('f4')
        if case in (2,4):
            q[:2,0]=.3
        for i in range(16):
            b=Block(i)
            b.fit(view(x,i//4))
            f=b.apply(view(q,i//4))
            for size in (1,3,7):
                z=np.vstack([b.apply(view(q[j:j+size],i//4)) for j in range(0,len(q),size)])
                rows.append(dict(channels=c,steps=t,branch=i,batch=size,
                                 columns=f.shape[1],max_error=np.max(abs(z-f)),unequal=np.sum(z!=f)))
    df=save('25/batch_checks',rows)
    print(df.groupby('branch').agg({'max_error':'max','unequal':'sum'}).to_string())
    assert df.max_error.max()<1.e-6


if __name__=='__main__':
    with threadpool_limits(1):
        run()
