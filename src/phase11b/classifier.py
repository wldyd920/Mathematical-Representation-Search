"""Reusable inference wrapper for the already fixed 11B pipeline."""
from pathlib import Path
from local import Local,np,StandardScaler,RidgeClassifier


class SignalClassifier:
    def fit(self,x,y):
        x=np.asarray(x,float)
        y=np.asarray(y)
        if x.ndim!=2 or y.ndim!=1 or len(x)!=len(y) or not np.isfinite(x).all():
            raise ValueError("Provide finite (examples, positions) data and one class per example")
        self.length=x.shape[1]
        self.local=Local("multi").fit(x)
        scaler=StandardScaler()
        z=scaler.fit_transform(self.local.transform(x))
        clf=RidgeClassifier(alpha=.1*len(x),solver="cholesky").fit(z,y)
        if len(clf.classes_)<2:
            raise ValueError("At least two classes are required")
        self.mean,self.scale=scaler.mean_,scaler.scale_
        self.coef,self.intercept=clf.coef_,clf.intercept_
        self.labels=clf.classes_
        if self.labels.dtype.kind=="O":
            if not all(isinstance(v,str) for v in self.labels):
                raise ValueError("Use string or numeric class labels")
            self.labels=self.labels.astype(str)
        return self

    def predict(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=self.length or not np.isfinite(x).all():
            raise ValueError("Expected finite signals of the fitted length")
        z=self.local.transform(x)
        z-=self.mean
        z/=self.scale
        out=z@self.coef.T+self.intercept
        idx=(out.ravel()>0).astype(int) if len(self.labels)==2 else out.argmax(1)
        return self.labels[idx]

    def save(self,path):
        np.savez_compressed(path,order=self.local.order,ds=list(self.local.cuts),
                            thresholds=np.stack(list(self.local.cuts.values())),
                            mean=self.mean,scale=self.scale,coef=self.coef,
                            intercept=self.intercept,labels=self.labels)

    @classmethod
    def load(cls,path):
        obj=cls()
        with np.load(path,allow_pickle=False) as archive:
            obj.local=Local("multi")
            obj.local.order=archive["order"]
            obj.length=len(obj.local.order)
            obj.local.cuts=dict(zip(archive["ds"],archive["thresholds"]))
            for k in ("mean","scale","coef","intercept","labels"):
                setattr(obj,k,archive[k])
        return obj


if __name__=="__main__":
    from download import SELECTED,ROOT,pd
    from data import series
    from tempfile import TemporaryDirectory
    scores=pd.read_csv(ROOT/"results/phase11b/results.csv").set_index("dataset")
    with TemporaryDirectory() as tmp:
        file=Path(tmp)/"test.npz"
        for k in SELECTED:
            a,y=series(k,"TRAIN")
            b,t=series(k,"TEST")
            model=SignalClassifier().fit(a,y)
            model.save(file)
            result=SignalClassifier.load(file).predict(b)
            assert np.isclose(100*np.mean(result==t),scores.loc[k,"multi"],atol=1.e-6),k
            np.testing.assert_array_equal(result,model.predict(b))
    print("Round-trip predictions and published accuracy verified on all 12 tasks")
