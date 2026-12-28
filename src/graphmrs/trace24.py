"""Explain the first real D feedback episode and a deployed formula. No query data needed."""
from threadpoolctl import threadpool_limits
from shared import HERE,table,save,np
from feedback import Updater,restore,distribution,cond_logp,reward
from policy import UNIVERSE,CODES,best_fixed
from predictor import material,pack,predict,torch
from programs import Program


def run():
    key="seed==2401 and step==1 and arm=='D'"
    data=table('24/feedback').query(key).sort_values('slot')
    state=table('24/updates').query(key).iloc[0]
    assert len(data)==5 and data.dataset.nunique()==1
    d=data.iloc[0].dataset
    z=table('24/context').set_index('dataset').loc[d].to_numpy(dtype='f4')
    w=Updater('D',*restore(HERE/'A.npz'),material(),best_fixed(np.arange(50)))
    ids,est,logs,_=w.submit(z,(2401,d))
    assert [CODES[i] for i in ids]==data.program.tolist()
    assert np.allclose(data.estimated,est[:,0])
    assert np.allclose(data.logp.iloc[2:].astype(float),logs)
    measured=np.stack([data.hits/data.n,np.log(data.fit.clip(lower=1.e-6)),np.log(data.feature_bytes)],axis=-1)
    u=reward(torch.tensor(measured,dtype=torch.float32))
    changes=w.refresh(z,ids,measured,(2401,d))
    for name in ['delta_pred','delta_gen','pred_loss','gen_loss']:
        assert abs(changes[name]-state[name])<1.e-7
    after=predict(w.pred,z,[UNIVERSE[i] for i in ids])[0]
    with torch.no_grad():
        post=cond_logp(distribution(w.gen,z),ids).numpy()
    rows=[]
    for i,r in enumerate(data.itertuples()):
        rows.append(dict(dataset=d,slot=i,role=r.role,program=r.program,
                  predicted_before=est[i,0],observed=r.hits/r.n,predicted_after=after[i,0],
                  seconds=r.fit,feature_bytes=r.feature_bytes,reward=u[i].item(),
                  advantage=((u[i]-u[0])/.1).clamp(-2,2).item() if i>=2 else None,
                  conditional_before=np.exp(logs[i-2]) if i>=2 else None,
                  conditional_after=np.exp(post[i-2]) if i>=2 else None))
    print(save('24/example',rows).round(7).to_string(index=False))
    net,_=restore(HERE/'D.npz')
    panel=table('25/AustraliaRainfall_disc/forecasts').query("method=='D'").sort_values('rank')
    ps=[Program.read(s) for s in panel.program]
    with torch.no_grad():
        h=net.enc(*pack([p.graph() for p in ps])).numpy()
    assert np.isfinite(h).all() and h.shape==(16,32)
    vectors=panel[['rank','program','formula','expected_accuracy','score']].copy()
    vectors[['h'+str(k) for k in range(32)]]=h
    save('25/example_vectors',vectors)


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
