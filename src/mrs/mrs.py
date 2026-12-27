"""MRS time-series classifier. The inference and training path uses no network service."""
from pathlib import Path
import json
import shutil
import time
import numpy as np
from signals import Signals,safe,line
from circuits import ALPHA,mix
from routing import route,screen_errors,subset
from forecast import BASE,WIDE,RECIPES,branches,summaries,pilot
from estimator import grid,after,DEFAULT
from compiled import Layer,batches,block,compile_layer,train_block,extend
from project import full,project

PORTABLE=('mrs.py','compiled.py','circuits.py','signals.py','frequency.py','routing.py',
          'estimator.py','forecast.py','project.py')
FAMILY={'R':'dilated filters and four threshold summaries','H':'competing signed filter groups',
        'Q':'multiscale interval quantiles','X':'amplitude, aligned values and lag relationships',
        'C':'frequency bands and log covariance features'}


def raw_array(X):
    x=np.asarray(X,dtype=np.float64)
    if x.ndim==2:
        x=x[:,None,:]
    if x.ndim!=3 or min(x.shape)==0 or x.shape[-1]<2:
        raise ValueError('Use [n, time] or [n, channels, time], with at least two time points.')
    return x


def clean(x):
    if x.shape[1]>24:
        x=x[:,line(x.shape[1],24),:]
    keep=np.isfinite(x)
    if not keep.all():
        x=x.copy()
        for i,j in np.argwhere(~keep.all(2)):
            ok=keep[i,j]
            x[i,j]=np.interp(np.arange(x.shape[2]),np.flatnonzero(ok),x[i,j,ok]) if ok.any() else 0.
    if x.shape[-1]>2048:
        x=x[...,line(x.shape[-1],2048)]
    if x.shape[-1]<10:
        t=np.arange(x.shape[-1])
        steps=np.linspace(0,len(t)-1,16)
        x=np.asarray([[np.interp(steps,t,u) for u in row] for row in x])
    return safe(x)


def encode(y,n):
    labels=np.asarray(y)
    if labels.ndim!=1 or len(labels)!=n or n<2 or labels.dtype.kind not in 'iufbUS':
        raise ValueError('Use exactly one numeric or string label for each training case.')
    if labels.dtype.kind=='f' and not np.isfinite(labels).all():
        raise ValueError('Nonfinite labels.')
    classes,ids=np.unique(labels,return_inverse=True)
    if len(classes)<2:
        raise ValueError('Classification requires 2 or more classes.')
    return classes,np.eye(len(classes))[ids]


def choose(strategy,grid_scores,short):
    if strategy in RECIPES:
        return strategy
    if strategy=='direct':
        return RECIPES[short[:,0].argmax()]
    if strategy=='auto':
        return RECIPES[np.argmax([v['expected_pct'] for v in grid_scores])]
    raise ValueError('Unknown recipe.')


def formula(k,weights,m,n):
    parts=[]
    for j,w in weights.items():
        if w<=0:
            continue
        name=f'K_{j}'
        if 'radial' in k:
            name=f'({name} + centered_RBF_{j}) / 2'
        parts.append(f'{w:.12g} * {name}')
    return dict(kernel=' + '.join(parts),output='classes[argmax(scores(x))]',
            scores='mean(Y) + K(x,train) @ solve(K + 0.15 I, Y - mean(Y))' if n==m else
                   'mean(Y) + (K(x,landmarks) @ V - mean(Z)) @ B',
            objective='sum of squared errors + 0.15 * squared coefficient norm; unpenalized intercept',
            projection=None if n==m else 'V = U * diag(1/sqrt(lambda)), Z=K(train,landmarks) @ V, '
                       'B=ridge(center(Z),center(Y),0.15)',
            descriptions={j:FAMILY[j] for j,w in weights.items() if w>0})


class MRSClassifier:
    """Select a signal program from eight options and fit its parameters."""
    def __init__(self,recipe='auto',landmarks=1536,batch=128,parameters=None):
        if recipe not in ('auto','direct',*RECIPES):
            raise ValueError(f'Unknown recipe {recipe!r}.')
        if not isinstance(landmarks,int) or landmarks<2 or not isinstance(batch,int) or batch<1:
            raise ValueError('Use a positive batch size and at least two landmarks.')
        self.recipe=recipe
        self.landmarks=landmarks
        self.batch=batch
        self.parameters=Path(parameters) if parameters is not None else DEFAULT

    def estimate(self,X,y):
        """Compact pilot only. Expected accuracy in percent; costs are local proxies."""
        x=clean(raw_array(X))
        _,targets=encode(y,len(x))
        return grid(x,targets,path=self.parameters)[0]

    def fit(self,X,y,*,include_estimates=True):
        """Nonlearned controls may omit forecasts to avoid charging them AutoML overhead."""
        if self.recipe=='auto' and not include_estimates:
            raise ValueError('The learned selector requires estimates.')
        if hasattr(self,'layers_'):
            del self.layers_
        start=time.perf_counter()
        raw=raw_array(X)
        x=clean(raw)
        n=len(raw)
        self.shape_=raw.shape[1:]
        self.classes_,Y=encode(y,n)
        if include_estimates:
            self.candidates_,p=grid(x,Y,path=self.parameters)
            k=choose(self.recipe,self.candidates_,p['short'])
            selected=self.candidates_[RECIPES.index(k)]
            for candidate,small in zip(self.candidates_,p['short']):
                candidate['pilot_hit_pct']=float(small[0]*100)
        else:
            self.candidates_=[]
            selected=None
            k=self.recipe
            p={'rows':0}
            if k=='direct':
                ix=subset(Y.argmax(1),96)
                p['rows']=len(ix)
                k=choose(k,[],pilot(x,Y,ix))
        self.recipe_=k
        before=time.perf_counter()
        self.budget_=WIDE if k.startswith('wide') else BASE
        nonlinear='radial' in k
        paths=branches(k)
        ii=subset(Y.argmax(1),self.landmarks,1704)
        m=len(ii)
        centers=x if m==n else x[ii]
        self.state_=Signals(self.budget_).fit(centers)
        layers={};bank={}
        for j in paths:
            feat,K=train_block(self.state_,centers,j,nonlinear)
            layers[j]=feat
            bank[j]=K
        if len(paths)>2:
            mix_weights=route(screen_errors(bank,Y[ii]))
        else:
            mix_weights=np.ones(len(paths))/len(paths)
        self.weights_={j:float(w) for j,w in zip(paths,mix_weights)}
        merged=mix(list(bank.values()),mix_weights)
        post=None
        if n==m:
            solution=full(merged.k,Y)
            if include_estimates:
                post=after(p,k,summaries(merged,Y),self.parameters)
        else:
            L=np.empty((n,m))
            L[ii]=merged.k
            rest=np.setdiff1d(np.arange(n),ii)
            for sl in batches(len(rest),max(256,self.batch)):
                r=rest[sl]
                u=x[r]
                L[r]=sum(w*extend(self.state_,j,layers[j],u,self.batch,nonlinear)
                          for j,w in self.weights_.items() if w>0)
            solution=project(merged.k,L,Y)
        self.bias_=solution.bias
        self.layers_={j:compile_layer(layers[j],w*solution.weight,nonlinear)
                      for j,w in self.weights_.items() if w>0}
        self.formula_=formula(k,self.weights_,m,n)
        self.report_=dict(strategy=self.recipe,recipe=k,shape=list(raw.shape),effective_shape=list(x.shape),
                   training_targets=n,landmarks=m,rank=solution.rank if n>m else None,classes=len(self.classes_),
                   lambda_ridge=ALPHA,weights=self.weights_,pilot_cases=int(p['rows']),
                   contains_transformed_examples=nonlinear,forecast=selected,after_fit=post,
                   forecast_extrapolated=n>768 or m<n or raw.shape[1]>24 or raw.shape[-1]>2048,
                   projection_used=n>m,weights_from_landmarks=m<n,
                   estimated_time_scope='feature fit and head proxy, excluding query, pilot and reporting',
                   interval_scope='empirical 90% source calibration across all recipes, no shift guarantee',
                   formula=self.formula_,pilot_and_input_s=before-start,model_s=time.perf_counter()-before)
        return self

    def decision_function(self,X):
        """Uncalibrated per-class scores, not class probabilities."""
        if not hasattr(self,'layers_'):
            raise ValueError('Fit or load a classifier first.')
        x=raw_array(X)
        if x.shape[1:]!=self.shape_:
            raise ValueError(f'Expected (channel,time) = {self.shape_}.')
        out=np.empty((len(x),len(self.classes_)))
        for sl in batches(len(x),self.batch):
            u=clean(x[sl])
            h=out[sl]
            h[:]=self.bias_
            for k,v in self.layers_.items():
                h+=v.apply(block(self.state_,u,k))
        if not np.isfinite(out).all():
            raise ArithmeticError('Nonfinite decision scores.')
        return out

    def predict(self,X):
        scores=self.decision_function(X)
        return self.classes_[scores.argmax(1)]

    def save(self,file):
        """Write a numeric NPZ archive with JSON metadata. Will not replace an existing file."""
        schema,arr=self.state_.arrays()
        spec=dict(version=1,report=self.report_,candidates=self.candidates_,signal=schema,
                  layers=list(self.layers_),batch=self.batch,limit=self.landmarks)
        all_arrays={'spec':np.array(json.dumps(spec,allow_nan=False,ensure_ascii=False)),
                    'classes':self.classes_,'bias':self.bias_,**arr}
        for k,layer in self.layers_.items():
            all_arrays.update({k+'_'+s:v for s,v in layer.arrays().items()})
        if any(x.dtype.hasobject for x in all_arrays.values()):
            raise TypeError('Only plain arrays can be saved.')
        with Path(file).open('xb') as f:
            np.savez(f,**all_arrays)
        return self

    @classmethod
    def load(cls,file):
        with np.load(file,allow_pickle=False) as a:
            desc=json.loads(a['spec'].item())
            if desc['version']!=1:
                raise ValueError('Unsupported model version.')
            info=desc['report']
            m=cls(info['strategy'],desc['limit'],desc['batch'])
            m.report_=info
            m.recipe_=info['recipe']
            m.shape_=tuple(info['shape'][1:])
            m.weights_=info['weights']
            m.formula_=info['formula']
            m.candidates_=desc['candidates']
            m.state_=Signals.restore(desc['signal'],a)
            m.budget_=m.state_.b
            m.classes_=a['classes']
            m.bias_=a['bias']
            m.layers_={k:Layer.load({p[2:]:a[p] for p in a.files if p.startswith(k+'_')})
                      for k in desc['layers']}
        return m

    def export(self,directory):
        """Self-contained Python source, formula, prediction code and refit script."""
        dest=Path(directory)
        dest.mkdir(parents=True,exist_ok=False)
        self.save(dest/'model.npz')
        data=dict(model=self.report_,candidates=self.candidates_,classes=self.classes_.tolist())
        (dest/'formula.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',
                                         encoding='utf-8')
        for name in PORTABLE:
            shutil.copyfile(Path(__file__).with_name(name),dest/name)
        shutil.copyfile(self.parameters,dest/'estimates.json')
        for name,script in [('predict.py',PREDICT),('retrain.py',REFIT)]:
            (dest/name).write_text(script,encoding='utf-8')
        (dest/'requirements.txt').write_text('numpy==1.26.4\nscipy==1.13.1\nnumba==0.60.0\n',encoding='ascii')
        return dest


PREDICT="""from pathlib import Path
import sys
import numpy as np
from mrs import MRSClassifier

if __name__=='__main__':
    m=MRSClassifier.load(Path(__file__).with_name('model.npz'))
    x=np.load(sys.argv[1],allow_pickle=False)
    scores=m.decision_function(x)
    with Path(sys.argv[2]).open('xb') as f:
        np.savez(f,scores=scores,labels=m.classes_[scores.argmax(1)])
"""

REFIT="""from pathlib import Path
import sys
import json
import numpy as np
from mrs import MRSClassifier

if __name__=='__main__':
    base=Path(__file__).parent
    d=json.loads((base/'formula.json').read_text(encoding='utf-8'))['model']
    with np.load(base/'model.npz',allow_pickle=False) as file:
        cfg=json.loads(file['spec'].item())
    with np.load(sys.argv[1],allow_pickle=False) as file:
        m=MRSClassifier(d['strategy'],landmarks=cfg['limit'],batch=cfg['batch'])
        m.fit(file['X'],file['y'],include_estimates=d['forecast'] is not None)
    m.save(sys.argv[2])
"""


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Create a portable classifier from an NPZ containing X and y.')
    p.add_argument('training')
    p.add_argument('new_folder')
    p.add_argument('--recipe',default='auto',choices=('auto','direct',*RECIPES))
    p.add_argument('--landmarks',type=int,default=1536)
    args=p.parse_args()
    with np.load(args.training,allow_pickle=False) as data:
        model=MRSClassifier(args.recipe,args.landmarks).fit(data['X'],data['y'])
    model.export(args.new_folder)
    print(json.dumps(model.report_,indent=2,ensure_ascii=False,allow_nan=False))
