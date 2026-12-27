"""Predict candidate accuracy (%) and approximate training seconds for a labelled task."""
import json
from pathlib import Path
import numpy as np
from forecast import RECIPES,Predictor,inputs,code,design,complexity

DEFAULT=Path(__file__).with_name('estimates.json')


def load_params(path=None):
    params=json.loads(Path(path or DEFAULT).read_text(encoding='utf-8'))
    if params['version']!=1 or tuple(params['recipes'])!=RECIPES:
        raise ValueError('incompatible forecast file')
    return params


def predict_grid(features,params,method):
    if method=='mean':
        return np.array(params['mean'])
    predictor=Predictor.load(params['estimators'][method])
    if method=='time':
        return np.exp(predictor.predict(features['complexity']))
    name=method if method not in {'mixed','paper'} else 'static'
    Z=design(features['raw'],features['near'],features['short'],np.stack([code(k) for k in RECIPES]),name)
    return np.clip(predictor.predict(Z),0.,100.)


def grid(X,Y,method='pilot',path=None):
    # For the public comparison of all estimates we also calculate the compact pilot.
    params=load_params(path)
    descriptors=inputs(X,Y)
    p=predict_grid(descriptors,params,method)
    secs=predict_grid(descriptors,params,'time')
    width=params['bands'][method]['all']
    scale=np.exp(params['bands']['time']['all'])
    return [dict(recipe=name,expected_pct=float(a),lower_pct=max(float(a-width),0.),
             upper_pct=min(100.,float(a+width)),fit_seconds=float(b),lower_seconds=float(b/scale),
             upper_seconds=float(b*scale)) for name,a,b in zip(RECIPES,p,secs)],descriptors


def after(descriptors,recipe,statistics,path=None):
    params=load_params(path)
    post=Predictor.load(params['estimators']['post'])
    ix=RECIPES.index(recipe)
    x=design(descriptors['raw'],descriptors['near'],descriptors['short'][ix:ix+1],
             code(recipe)[None],'post',np.array(statistics)[None])
    p=float(post.predict(x).clip(0,100)[0])
    width=params['bands']['post']['all']
    return dict(expected_pct=p,lower_pct=max(0.,p-width),upper_pct=min(100.,p+width))
