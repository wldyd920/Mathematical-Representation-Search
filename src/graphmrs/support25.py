"""Describe the pretraining support. Uses training context only, no query or new model selection."""
from shared import table,save,np,HERE
from feedback import restore
from panel25 import PANEL,train
from data22 import describe
from predictor import torch
from threadpoolctl import threadpool_limits


def report():
    prior=table('22/context').set_index('dataset').to_numpy(dtype='f4')
    transfer=table('24/context').set_index('dataset')
    controls=[]
    for state in ('A','D'):
        for m in restore(HERE/(state+'.npz')):
            controls.append((m.context.mu.detach().numpy(),m.context.sd.detach().numpy()))
    mu,sd=controls[0]
    for a,b in controls:
        assert np.array_equal(a,mu) and np.array_equal(b,sd)
    assert np.allclose(prior.mean(0),mu,atol=1.e-5)
    n_train=np.exp(prior[:,0]).round().astype(int)
    lo=prior.min(0)
    hi=prior.max(0)
    print('prior',len(n_train),n_train.min(),np.median(n_train),n_train.max())
    rows=[]
    def append(d,z,group):
        scaled=(z-mu)/sd
        outside=np.where((z<lo)|(z>hi))[0]
        saturated=np.where(abs(scaled)>5)[0]
        rows.append(dict(dataset=d,group=group,n=round(np.exp(z[0])),n_min=n_train.min(),
                 n_max=n_train.max(),outside=len(outside),clipped=len(saturated),
                 log_n_before=scaled[0],log_n_after=np.clip(scaled[0],-5,5),
                 outside_features='|'.join('z'+str(i) for i in outside),
                 clipped_features='|'.join('z'+str(i) for i in saturated)))
    for d in sorted(set(table('24/choices').dataset)):
        append(d,transfer.loc[d].to_numpy(dtype='f4'),'transfer')
    for d in PANEL:
        x,y,_,_=train(d)
        append(d,describe(x,y),'outer' if d!=PANEL[-1] else 'auxiliary')
    df=save('25/train_range',rows)
    print(df.iloc[-9:,:9].round(3).to_string(index=False))
    print(df.groupby('group')[['outside','clipped']].median())


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        report()
