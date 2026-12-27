"""Small labelled toy signals. Does not download anything or write a model unless requested."""
import sys
from pathlib import Path
import numpy as np
from mrs import MRSClassifier


def toy(n=60,seed=1704):
    rng=np.random.default_rng(seed)
    y=np.arange(n)%3
    t=np.linspace(0.,1.,128)
    x=np.sin(2*np.pi*(2+y[:,None])*t+rng.uniform(0,2*np.pi,(n,1)))
    return x+rng.normal(0.,.35,(n,len(t))),np.array(['low','middle','high'])[y]


def main(dest=None):
    x,y=toy()
    query,_=toy(9,1705)
    model=MRSClassifier().fit(x,y)
    pred=model.predict(query)
    print('recipe',model.recipe_)
    print('kernel',model.formula_['kernel'])
    print('predicted accuracy (%), empirical interval and time',model.report_['forecast'])
    print('predictions',pred.tolist())
    if dest:
        path=model.export(dest)
        np.save(path/'example-query.npy',query,allow_pickle=False)
        np.savez(path/'example-train.npz',X=x,y=y)
        restored=MRSClassifier.load(path/'model.npz')
        np.testing.assert_array_equal(pred,restored.predict(query))
        print('saved and verified',path)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
