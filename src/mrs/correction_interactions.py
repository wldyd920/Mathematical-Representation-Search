"""Exploratory, post-result 2x2 crossover at the largest history correction."""
from tasks import np,pd,RES,save,raw,labels
from shortlist import build,ensemble


def main():
    a=pd.read_csv(RES/'12/layout_check.csv')
    row=a.iloc[(a.old-a.aligned).abs().argmax()]
    assert row.dataset=='IRDS-SAR'
    x,y,_=raw(row.dataset,'TRAIN','l_sources')
    v,t,_=raw(row.dataset,'TEST','l_sources')
    targets=np.searchsorted(np.unique(y),t)
    Y=labels(y)
    out=[]
    for j in ['lag','covariance']:
        for k in ['blocks','wavelet']:
            names=['motif',j,k]
            score,pool,w,_=ensemble({key:build(key,x,v) for key in names},Y)
            pred=score.argmax(1)
            r=(pred==targets).sum()
            pred_loo=Y-sum(tq.residual*weight for tq,weight in zip(pool,w))
            out.append(dict(dataset=row.dataset,second=j,third=k,correct=r,n=len(t),accuracy=100*r/len(t),
                 errors_by_class='|'.join(str(int((pred[targets==c]!=c).sum())) for c in range(Y.shape[1])),
                 leading=pool[w.argmax()].formula,weight=w.max(),approx_train_acc=100*(pred_loo.argmax(1)==Y.argmax(1)).mean()))
    df=save(out,'12/layout_interactions')
    np.testing.assert_allclose(df.accuracy.iloc[[0,-1]],[row.old,row.aligned],atol=1.e-6)
    print(df[['second','third','correct','accuracy','leading','approx_train_acc']].to_string(index=False))


if __name__=='__main__':
    main()
