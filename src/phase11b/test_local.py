from local import *


def main():
    assert FILTERS.shape==(9,84) and np.all(FILTERS.sum(0)==0)
    assert len(np.unique(FILTERS.T,axis=0))==84
    x=np.random.default_rng(71).normal(size=(12,80))
    for method in ["single","multi","permuted"]:
        m=Local(method).fit(x)
        a=m.transform(x)
        assert a.shape==(12,3*84*len(dilations(80)))
        assert 0<=a.min()<=a.max()<=1
        cuts={d:v.copy() for d,v in m.cuts.items()}
        v=m.transform(x[:3]*3+7)
        np.testing.assert_allclose(a[:3],v,atol=.00001)
        for d,c in cuts.items():
            np.testing.assert_array_equal(c,m.cuts[d])
        d=max(cuts)
        z=normalize(x)[:,m.order]
        elapsed=np.array([z[0,j+np.arange(9)*d]@FILTERS[:,0] for j in range(80-8*d)])
        col=a.shape[1]-len(cuts[d])*84
        assert abs(a[0,col]-np.mean(elapsed>cuts[d][0,0]))<1.e-6
    print("84 filters, paired dimensions, training-only thresholds and direct calculation verified")


if __name__=="__main__":
    main()
