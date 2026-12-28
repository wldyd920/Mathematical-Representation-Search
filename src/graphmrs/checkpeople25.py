"""Recompute the 200 TRAIN-only participant scores from predictions, not summary tables."""
import numpy as np
from sklearn.metrics import confusion_matrix
from shared import save,table,digest
from crowd25 import DATA,RAW
from groups25 import original_groups
from panel25 import train


def main():
    _,y,_,_=train(DATA)
    ids,ntest,overlap=original_groups(DATA)
    assert ntest==3 and overlap==0 and len(ids)==len(y)==9456
    choices=table('25/crowd/choices')
    groups=table('25/groups/people_weights')
    scores=table('25/crowd/scores').set_index(['fold','method'])
    updates=table('25/groups/people_scores').set_index(['fold','method'])
    assert scores.index.is_unique and updates.index.is_unique
    rows=[]
    for fold,subject in enumerate(np.unique(ids)):
        labels=y[ids==subject]
        cache={}
        baseline={}
        for key,fits,results in [('row',choices,scores),('group',groups,updates)]:
            for arm,a in fits[fits.fold==fold].groupby('method',sort=True):
                row=results.loc[fold,arm]
                for code in a.program:
                    if code not in cache:
                        with np.load(RAW/str(fold)/(code+'.npz'),allow_pickle=False) as d:
                            cache[code]=d['hat']
                # Independently recompute binary votes and use the lowest label for a tie.
                hats=np.stack([cache[p] for p in a.program])
                assert np.isin(hats,[0,1]).all()
                w=a.weight.to_numpy()
                s0=w@(hats==0)
                s1=w@(hats==1)
                if len(w)>1:
                    assert min(abs(s1-s0))>1.e-10
                pred=(s1>s0).astype('<i8')
                sha=digest(pred.tobytes())
                if key=='row':
                    assert sha==row.prediction_sha
                    baseline[arm]=pred
                else:
                    assert (pred!=baseline[arm]).sum()==row.different
                mat=confusion_matrix(labels,pred,labels=[0,1])
                assert mat.sum()==row.n and mat.trace()==row.hits
                assert abs(100*mat.trace()/mat.sum()-row.accuracy)<1.e-8
                assert abs(100*np.mean(mat.diagonal()/mat.sum(axis=1))-row.balanced)<1.e-8
                rows.append(dict(fold=fold,validation=key,method=arm,n00=mat[0,0],n01=mat[0,1],
                             n10=mat[1,0],n11=mat[1,1],prediction_sha=sha))
    assert len(rows)==200
    save('25/crowd/confusion',rows)
    print('Checked',len(rows),'participant scores and all recorded votes from the TRAIN-only cache.')


if __name__=='__main__':
    main()
