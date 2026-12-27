"""A closed vocabulary of differentiable losses and stateful optimizer programs."""
from dataclasses import dataclass,asdict
import numpy as np
from scipy.special import logsumexp
from circuits import ALPHA

STEPS=16


@dataclass(frozen=True)
class Loss:
    first:str='square'
    second:str='square'
    coefficient:float=1.
    width:float=.5
    margin:float=0.
    balance:float=0.
    smooth:float=0.


@dataclass(frozen=True)
class Update:
    kind:str='spectral'
    step:float=1.
    power:float=1.
    memory:float=0.
    ahead:bool=False
    feedback:float=0.
    decay:float=0.


@dataclass(frozen=True)
class Rule:
    loss:Loss
    update:Update
    alpha:float=ALPHA

    @staticmethod
    def restore(obj):
        return Rule(Loss(**obj['loss']),Update(**obj['update']),obj['alpha'])


EXACT=Rule(Loss(),Update('closed'))
CE=Loss('logits','logits',width=1.)


def grammar(seed=1601):
    rng=np.random.default_rng(seed)
    def draw(values):
        return values[rng.integers(len(values))]
    losses=[]; updates=[]
    while len(losses)<8:
        terms=['square','softabs','logcosh','logits']
        a=draw(terms)
        terms.remove(a)
        b=draw(terms)
        loss=Loss(a,b,draw([.25,.5,.75]),draw([.125,.25,.5]),draw([0.,.25,.5]),
                  draw([0.,.25,.5]),draw([0.,.04,.1]))
        if loss not in losses:
            losses.append(loss)
    while len(updates)<8:
        momentum=draw([0.,.25,.5,.7])
        update=Update('spectral',draw([.4,.65,.9,1.]),draw([0.,.5,.8,1.]),momentum,
                      bool(momentum and draw([0,1])),draw([0.,.7,2.]),draw([0.,.5,.9]))
        if update not in updates:
            updates.append(update)
    return losses,updates


def families():
    losses,updates=grammar()
    arms=dict(joint=[Rule(t,u) for t,u in zip(losses,updates)],
        loss=[Rule(t,Update()) for t in losses],update=[Rule(Loss(),u) for u in updates],
        shifted=[Rule(t,updates[(j+1)%8]) for j,t in enumerate(losses)],
        adam=[Rule(CE,Update('adam',r)) for r in [.001,.003,.01,.03,.1,.3,.6,1.]],
        gradient=[Rule(CE,Update(step=r,power=0.)) for r in [.025,.05,.1,.2,.4,.8,1.2,1.7]],
        ridge=[Rule(Loss(),Update('closed'),a) for a in [.001,.01,.05,.15,.5,1.5,5.,15.]])
    assert all(len(set(a))==8 for a in arms.values())
    return arms


def term(scores,t,loss,code,with_loss=False):
    w=loss.width
    delta=scores-t
    if code=='square':
        return delta,(.5*np.sum(delta**2,1) if with_loss else None)
    if code=='softabs':
        r=np.sqrt(1+(delta/w)**2)
        return delta/r,(w*w*(r-1).sum(1) if with_loss else None)
    if code=='logcosh':
        r=delta/w
        return w*np.tanh(r),(w*w*(np.logaddexp(r,-r)-np.log(2.)).sum(1) if with_loss else None)
    if code=='logits':
        logits=(scores-loss.margin*t)/w
        u=logits-logits.max(1,keepdims=True)
        prob=np.exp(u)
        normal=prob.sum(1,keepdims=True)
        p=prob/normal
        return w*(p-t),(w*w*(np.log(normal[:,0])-(u*t).sum(1)) if with_loss else None)
    raise ValueError(code)


def targets(Y,loss):
    y=(1-loss.smooth)*Y+loss.smooth/Y.shape[1]
    freq=np.sum(Y*Y.mean(0),axis=1)
    if np.min(freq)<=0:
        raise ValueError('invalid class assignment')
    w=freq**(-loss.balance)
    return y,(w/w.mean())[:,None]


def residual(scores,target,loss,with_loss=False):
    y,w=target
    a,r=term(scores,y,loss,loss.first,with_loss)
    z=loss.coefficient
    if z!=1:
        b,t=term(scores,y,loss,loss.second,with_loss)
        a=z*a+(1-z)*b
        if with_loss:
            r=z*r+(1-z)*t
    return a*w,(float(r@w[:,0]) if with_loss else None)


class Basis:
    """Symmetric square root; no preferred eigenspace or eigenvector sign."""
    def __init__(self,block,Y):
        e,U=np.linalg.eigh((block.k+block.k.T)/2.)
        if e.min()<-1.e-7:
            raise ValueError('kernel is not PSD')
        keep=e>max(1.,e.max())*1.e-11
        self.e=np.where(keep,e,0.)
        self.U=U
        self.Z=(U*np.sqrt(self.e))@U.T
        self.Zv=(block.l@U*(keep/np.sqrt(np.maximum(e,1.e-20))))@U.T
        self.Y=Y
        self.mean=Y.mean(0)
        self.precision={}

    def op(self,weight,power,alpha):
        # A class-dependent Hessian upper bound is weight.max()*K + alpha*I.
        key=(weight,power,alpha)
        if key not in self.precision:
            spectrum=weight*self.e+alpha
            d=spectrum**(-power)*spectrum.max()**(power-1)
            self.precision[key]=(self.U*d)@self.U.T
        return self.precision[key]

    def run(self,rule,steps=STEPS,return_loss=False):
        a=rule.alpha
        u=rule.update
        Y=self.Y
        if u.kind=='closed':
            w=self.op(1.,1.,a)@(self.Z.T@(Y-self.mean))
        else:
            w=np.zeros_like(Y)
            velocity=np.zeros_like(w)
            second=np.zeros_like(w)
            previous=None
            t=targets(Y,rule.loss)
            if u.kind=='spectral':
                P=self.op(float(t[1].max()),u.power,a)
            for k in range(steps):
                at=w+u.memory*velocity if u.ahead else w
                error,_=residual(self.Z@at+self.mean,t,rule.loss)
                g=self.Z.T@error+a*at
                if u.kind=='adam':
                    velocity=.9*velocity+.1*g
                    second=.999*second+.001*g**2
                    m=velocity/(1-.9**(k+1))
                    v=second/(1-.999**(k+1))
                    w-=u.step*m/(np.sqrt(v)+1.e-8)
                elif u.kind=='spectral':
                    gain=u.step*(1-u.decay*k/max(1,steps-1))
                    if u.feedback and previous is not None:
                        cosine=np.sum(g*previous)/max(1.e-12,np.linalg.norm(g)*np.linalg.norm(previous))
                        gain/=1+u.feedback*max(0.,-cosine)
                    velocity=u.memory*velocity-gain*(P@g)
                    w+=velocity
                    previous=g
                else:
                    raise ValueError(u.kind)
        if not np.isfinite(w).all() or np.max(abs(w))>1.e8:
            raise ArithmeticError('divergence')
        pred=self.Zv@w+self.mean
        if return_loss:
            t=targets(Y,rule.loss)
            grad,f=residual(self.Z@w+self.mean,t,rule.loss,True)
            obj=(f+.5*a*np.sum(w*w))/len(Y)
            return pred,w,obj,float(np.linalg.norm(self.Z.T@grad+a*w))
        return pred


def criterion(p,t):
    ix=np.arange(len(p))
    truth=t.argmax(1)
    wrong=(p.argmax(1)!=truth).mean()
    rank=(p>p[ix,truth,None]).sum(1).mean()/max(1,p.shape[1]-1)
    u=(p-p.mean(1,keepdims=True))/np.maximum(p.std(1,keepdims=True),1.e-7)
    nll=(logsumexp(u,axis=1)-u[ix,truth]).mean()
    return float(wrong+.25*rank+.01*nll)
