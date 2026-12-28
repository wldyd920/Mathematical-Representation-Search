"""Rebuild 30 outer-panel contrasts and control the family of two-sided sign tests."""
import math
from shared import OUT,save,np,pd


def sensitivity():
    pairs=pd.read_csv(OUT/'25/contrasts.csv')
    frame=pd.read_csv(OUT/'25/metrics.csv')
    frame=frame[(frame.auxiliary==0)&(frame.method!='D_full')]
    assert len(pairs)==30 and not pairs.duplicated(['metric','left','right']).any()
    out=[]
    for test in pairs.itertuples():
        s=frame.pivot(index='dataset',columns='method',values=test.metric).dropna()
        d=s[test.left]-s[test.right]
        assert len(d)==test.n and abs(d.mean()-test.mean)<1.e-8
        pos=sum(d>1.e-9)
        neg=sum(d< -1.e-9)
        n=pos+neg
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(pos,neg)+1))/2**n)
        assert (pos,neg)==(test.wins,test.losses) and abs(p-test.sign_p)<1.e-9
        minus=pd.Series({k:d.drop(k).mean() for k in d.index})
        assert abs(minus.min()-test.leave_one_min)<1.e-8 and abs(minus.max()-test.leave_one_max)<1.e-8
        out.append(dict(metric=test.metric,left=test.left,right=test.right,n=len(d),
                  mean=d.mean(),wins=pos,losses=neg,ties=len(d)-n,sign_p=p,
                  remove_for_min=minus.idxmin(),minimum=minus.min(),
                  remove_for_max=minus.idxmax(),maximum=minus.max()))
    df=pd.DataFrame(out)
    p=df.sign_p.sort_values()
    df['holm']=np.minimum(1,(p*np.arange(len(p),0,-1)).cummax())
    print(save('25/sensitivity',df).groupby('metric').holm.min())


if __name__=='__main__':
    sensitivity()
