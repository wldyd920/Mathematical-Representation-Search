"""Outer-level learning. No gradient through discretization or sklearn adapters."""
import copy
import torch
from torch.nn import functional as F
from policy import UNIVERSE, KNOWN, CODES, INDEX, Generator, proposals
from predictor import Forecast, objective, material, predict
from graph import pack
from shared import seedof, np, WORK, digest

ARMS="ABCDEFGH"
MARKS=(0,6,12,18)
SEEDS=(2401,2402,2403)
LR_PRED=.00065
LR_GEN=.0018


def distribution(net,q):
    return net(torch.as_tensor(q,dtype=torch.float32).view(1,-1))[0]


def sample_prob(logp,skip):
    mask=torch.ones_like(logp,dtype=torch.bool)
    mask[list(skip)]=False
    # The mixture is re-normalized on the allowed support after every draw.
    return .8*logp.masked_fill(~mask,-torch.inf).softmax(-1)+.2*mask/mask.sum()


def draws(logp,already,seed):
    r=np.random.default_rng(seed)
    picked=[]
    with torch.no_grad():
        for _ in range(3):
            probs=sample_prob(logp,already+picked).double().numpy()
            picked.append(int(r.choice(len(probs),p=probs/probs.sum())))
    return picked


def cond_logp(logp,ids):
    return torch.stack([sample_prob(logp,ids[:j])[idx].log()
                        for j,idx in enumerate(ids) if j>=2])


def reward(y,penalize=True):
    # y holds accuracy fraction, log(seconds) and log(training design matrix bytes).
    if not penalize:
        return y[:,0]
    return y[:,0]-.01*torch.log1p(y[:,1].exp()/.1)-.005*torch.log1p(y[:,2].exp()/2**20)


def loss_policy(arm,logp,ref,ids,y):
    u=reward(y,arm!='G')
    # Averages are over the three draws, not over the deterministic shortlist winner.
    if arm=='E':
        score=(logp[ids]-ref[ids])
        diff=u[:,None]-u[None,:]
        weights=(diff.abs()*10).clamp(max=1)
        base=F.softplus(-diff.sign()*(score[:,None]-score[None,:]))
        pg=(weights*base).sum()/weights.sum().clamp_min(1.)
    else:
        advantage=((u[2:]-u[0])/.1).clamp(-2,2).detach()
        pg=-(advantage*cond_logp(logp,ids)).mean()
    kl=(logp.exp()*(logp-ref)).sum()
    return pg+.12*kl


def param_change(before,module):
    total=0.
    for name,a in module.named_parameters():
        total+=float((a.detach()-before[name]).square().sum())
    return total**.5


def state_digest(module):
    return digest(b''.join(t.detach().contiguous().cpu().numpy().tobytes()
                          for t in module.state_dict().values()))


def checkpoint(worker,root):
    # Save only primitive NumPy arrays. The recovery procedure never unpickles data.
    data={k+':'+name:x.detach().cpu().numpy() for k,model in [('pred',worker.pred),('gen',worker.gen)]
          for name,x in model.state_dict().items()}
    np.savez_compressed(root,**data)


def restore(filename):
    pred,gen=Forecast(),Generator()
    with np.load(filename,allow_pickle=False) as state:
        for k,m in [('pred',pred),('gen',gen)]:
            s={name.split(':',1)[1]:torch.as_tensor(state[name]) for name in state.files
               if name.startswith(k+':')}
            m.load_state_dict(s)
    return pred.eval(),gen.eval()


def rank_offer(pred,gen,q,key):
    probs=gen.probabilities(q)[0]
    offer=proposals(probs,key)
    forecast=predict(pred,q,[UNIVERSE[j] for j in offer])[0]
    order=np.argsort(-forecast[:,1],kind="stable")
    return offer,order,forecast,probs


class Updater:
    def __init__(self,arm,base_pred,base_gen,prior,anchor):
        self.arm=arm
        self.pred=copy.deepcopy(base_pred)
        self.gen=copy.deepcopy(base_gen)
        self.ref=base_gen
        self.history=[]
        self.anchor=anchor
        self.z,self.y,self.ps=prior
        self.g=pack([p.graph() for p in self.ps[:96]])
        self.pop=torch.optim.AdamW(self.pred.parameters(),lr=LR_PRED,weight_decay=.015)
        self.gop=torch.optim.AdamW(self.gen.parameters(),lr=LR_GEN,weight_decay=.02)
    def submit(self,q,seed):
        offer,order,estimated,_=rank_offer(self.pred,self.gen,q,seedof((seed,"first")))
        pick=next(int(offer[j]) for j in order if int(offer[j])!=self.anchor)
        ids=[self.anchor,pick]
        with torch.no_grad():
            logp=distribution(self.gen,q)
            ids+=draws(logp,ids,seedof((seed,"explore")))
            logprobs=cond_logp(logp,ids).numpy()
        assert len(set(ids))==5 and np.isfinite(logprobs).all()
        full=predict(self.pred,q,[UNIVERSE[i] for i in ids])[0]
        return ids,full,logprobs,offer
    def refresh(self,q,ids,observed,seed):
        arm=self.arm
        x=torch.as_tensor(q,dtype=torch.float32).view(1,-1)
        g=pack([UNIVERSE[j].graph() for j in ids])
        raw=torch.tensor(observed,dtype=torch.float32)
        perm=np.arange(5)
        if arm=='F':
            # Cyclic shift ensures that every outcome is reassigned.
            perm=np.roll(perm,1+seedof((seed,'negative'))%4)
        y=raw[perm]
        delta_p=delta_g=gl=pl=0.
        if arm in 'BDEFGH':
            old={n:p.detach().clone() for n,p in self.pred.named_parameters()}
            self.pred.train()
            rng=np.random.default_rng(seedof((seed,'replay')))
            for _ in range(3):
                loss=objective(self.pred(x,g),y[None])
                if arm!='H':
                    j=rng.choice(len(self.z),size=3,replace=False)
                    loss=loss+.45*objective(self.pred(self.z[j],self.g),self.y[j,:96])
                    if self.history:
                        last=self.history[rng.integers(len(self.history))]
                        loss=loss+.35*objective(self.pred(last[0],last[1]),last[2][None])
                self.pop.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.pred.parameters(),1.)
                self.pop.step()
                pl+=float(loss.detach())/3
            self.pred.eval()
            delta_p=param_change(old,self.pred)
        if arm in 'CDEFGH':
            old={n:p.detach().clone() for n,p in self.gen.named_parameters()}
            logp=distribution(self.gen,q)
            with torch.no_grad():
                ref=distribution(self.ref,q)
            loss=loss_policy(arm,logp,ref,ids,y)
            self.gop.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gen.parameters(),1.)
            self.gop.step()
            gl=float(loss.detach())
            delta_g=param_change(old,self.gen)
        self.history.append((x,g,y))
        assert np.isfinite([delta_p,delta_g,pl,gl]).all()
        return dict(delta_pred=delta_p,delta_gen=delta_g,pred_loss=pl,gen_loss=gl,
                    outcome_order='-'.join(map(str,perm)))
