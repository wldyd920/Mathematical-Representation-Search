"""Gradient signs, support and weight roundtrip checks; all outcomes synthetic."""
from shared import save,np
import torch
from predictor import Forecast
from policy import Generator,UNIVERSE,INDEX,proposals
from feedback import reward,cond_logp,sample_prob,loss_policy,distribution,checkpoint,restore,state_digest
from types import SimpleNamespace
from shared import WORK


def main():
    torch.manual_seed(2444)
    torch.set_num_threads(1)
    q=torch.randn(7,47)
    net=Generator()
    p=net.probabilities(q)
    assert p.shape==(7,1024) and np.min(p)>0 and len(INDEX)==len(UNIVERSE)
    a=np.max(abs(p.sum(1)-1))
    assert a<2.e-6
    ids=[0,1,5,9,11]
    z=net(q[:1])[0]
    lprob=cond_logp(z,ids)
    for j,log in enumerate(lprob,2):
        v=sample_prob(z,ids[:j])
        assert v[ids[:j]].sum()==0 and (v[ids[j]]-log.exp()).abs()<1.e-6
    y=torch.tensor([[.6,-3.,11.],[.62,-3.,11.],[.92,-3.,11.],[.18,-3.,11.],[.6,-3.,11.]])
    rows=[dict(check='normalization',error=a)]
    for k in ['C','D','E','G']:
        v=torch.full_like(z,-np.log(1024),requires_grad=True)
        loss=loss_policy(k,v,v.detach(),ids,y)
        loss.backward()
        assert v.grad[5]<0 and v.grad[9]>0
        rows.append(dict(check=k+'_reward_gradient_sign',error=0))
    m=SimpleNamespace(pred=Forecast(),gen=net)
    loc=WORK/'synthetic_roundtrip.npz'
    checkpoint(m,loc)
    pred,gen=restore(loc)
    assert state_digest(gen)==state_digest(net) and state_digest(pred)==state_digest(m.pred)
    assert np.array_equal(p,gen.probabilities(q))
    rows.append(dict(check='reload',error=0))
    print(save('24/tests',rows))


if __name__=='__main__':
    main()
