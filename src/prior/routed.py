"""User-facing three-family classifier. The ranker is reusable across independent inputs."""
from inputs import np
from evaluate_prior import reduce_training,EXCLUDE
from shortlist import Prior,ensemble,build,average
from series_model import inputs
from settings import K

def apply_formula(name,bank):
    if '*' in name:
        a,b=name.split('*')
        return bank[a].multiply(bank[b]).center()
    op,terms=name[:-1].split('(')
    keys=terms.split('+')
    g=bank[keys[0]] if len(keys)==1 else average([bank[k] for k in keys])
    if op=='lin':return g
    if op=='rad':return g.rbf()
    if op=='cos':return g.norm()
    if op=='quad':return g.quad()
    raise ValueError('Unknown term')

class RoutedSearch:
    def __init__(self,prior=None):
        self.prior=Prior(EXCLUDE) if prior is None else prior

    def fit(self,x,y):
        x=inputs(x).copy()
        y=np.asarray(y)
        if y.ndim!=1 or len(y)!=len(x) or y.dtype.kind not in 'bUSiuf':
            raise ValueError('A scalar string or number per training sample is required')
        if y.dtype.kind=='f' and not np.isfinite(y).all():raise ValueError('Nonfinite class')
        self.x_,b=reduce_training(x,y)
        self.classes_,ix=np.unique(b,return_inverse=True)
        if len(self.classes_)<2:raise ValueError('Need two or more classes')
        Y=np.eye(len(self.classes_))[ix]
        names,scores=self.prior.rank(self.x_,Y)
        self.ranking_=dict(zip(names,map(float,scores)))
        self.selected_=names[:K]
        bank={key:build(key,self.x_,self.x_[:1]) for key in self.selected_}
        params={}
        _,pool,w,_=ensemble(bank,Y,params=params)
        self.formula=[dict(formula=pool[i].formula,weight=float(w[i]),alpha=float(pool[i].alpha))
                      for i in range(len(pool)) if w[i]>0]
        self.params_={item['formula']:params[item['formula']] for item in self.formula}
        return self

    def decision_function(self,x):
        x=inputs(x)
        if x.shape[1:]!=self.x_.shape[1:]:raise ValueError('Inconsistent channels or time points')
        bank={key:build(key,self.x_,x) for key in self.selected_}
        pred=np.zeros((len(x),len(self.classes_)))
        for item in self.formula:
            name=item['formula']
            dual,mu=self.params_[name]
            pred+=item['weight']*(apply_formula(name,bank).l@dual+mu)
        return pred

    def predict(self,x):
        return self.classes_[self.decision_function(x).argmax(1)]
