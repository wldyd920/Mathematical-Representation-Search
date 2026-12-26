"""End-to-end smoke test. Keep all fitted parameters inside a temporary directory."""
from tempfile import TemporaryDirectory
from mrs import Classifier,Path,np,torch,pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def check(x,y,q,cat=()):
    model=Classifier(categorical=cat).fit(x,y)
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/"selected.npz"
        model.save(p)
        other=Classifier.load(p)
        before,after=model.predict_proba(q),other.predict_proba(q)
        np.testing.assert_allclose(before,after,rtol=0,atol=1.e-6)
        assert np.allclose(after.sum(1),1)
        print(model.metadata["formula"],"reload max",float(abs(before-after).max()))
    return other


if __name__=="__main__":
    x,y=load_iris(return_X_y=True)
    a,b,s,t=train_test_split(x,y,test_size=.30,stratify=y,random_state=17)
    model=check(a,s,b)
    print("Iris accuracy",np.mean(model.predict(b)==t))
    demo=pd.DataFrame(dict(code=["blue","red"]*10,value=[1.,2.,3.,np.nan]*5))
    check(demo,np.array(["cat","dog"]*10),pd.DataFrame(dict(code=["green"],value=[np.nan])),[0])
    try:
        Classifier().fit(a,s,validation=(np.arange(90),np.arange(86,105)))
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("overlapping split accepted")
    print("Overlap check passed")
