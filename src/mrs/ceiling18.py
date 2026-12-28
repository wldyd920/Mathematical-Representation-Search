"""Reconstruct 240 clipped expectations from their frozen linear terms, without reselecting."""
import sys
import numpy as np
import pandas as pd
from tasks import new,digest,save
from estimator import load_params,Predictor,inputs,design,code,predict_grid,RECIPES
from lock18 import verify
from score18 import rd
from repeat18 import check_model
from stability18 import guarded

# Layout verified against forecast.static, forecast.neighborhood and forecast.design.
RAW=['log_n','log_classes','log_channels','log_length','log_per_class','max_freq',
     'min_freq','sum_squared_freq','zero_rate','log_mean_abs','log_sd','flat_rate',
     'variation','outlier_rate','lag1','lag2','lag4','lag8']
SHORT=['hit','mse','gap','effective']
CODES=np.stack([code(name) for name in RECIPES])


def decompose(x,Y,par):
    features=inputs(x,Y)
    a,b,c=(features[k] for k in ['raw','near','short'])
    z=design(a,b,c,CODES,'pilot')
    assert len(a)==len(RAW) and len(b)==14 and c.shape==(8,len(SHORT))
    assert z.shape==(8,len(a)+len(b)+CODES.shape[1]+7*11+4)
    reg=Predictor.load(par['estimators']['pilot'])
    terms=np.clip((z-reg.mean)/reg.sd,-6.,6.)*reg.coef
    out=reg.predict(z)
    quote=predict_grid(features,par,'pilot')
    assert np.max(abs(out-(reg.bias+terms.sum(1))))<1.e-8
    assert np.array_equal(out.clip(0,100),quote)
    components=[]
    for j,recipe in enumerate(RECIPES):
        val=terms[j]
        per=dict(zip(RAW,val[:len(a)]))
        start=len(a)+len(b)
        per.update(neighborhood=val[len(a):start].sum(),operations=val[start:start+CODES.shape[1]].sum(),
                   interactions=val[start+CODES.shape[1]:-4].sum())
        per.update(dict(zip(SHORT,val[-4:])))
        assert abs(reg.bias+sum(per.values())-out[j])<1.e-8
        components.append(dict(recipe=recipe,expected=quote[j],linear_output=out[j],
                 above=bool(out[j]>100.),below=bool(out[j]<0.),intercept=reg.bias,**per))
    return components


def go():
    verify()
    check_model()
    par=load_params()
    before=rd('inputs').query('pool=="sealed"')
    official=rd('estimates').set_index(['dataset','recipe'])
    decisions=rd('decision_effects').set_index('dataset')
    out=[];states=[]
    for row in before.itertuples():
        d=row.dataset
        x,y,_=new(d)
        classes,ids=np.unique(y,return_inverse=True)
        assert digest(x)==row.xhash and digest(ids)==row.yhash
        pieces=decompose(x,np.eye(len(classes))[ids],par)
        for r in pieces:
            delta=abs(r['expected']-official.loc[(d,r['recipe']),'pilot'])
            assert delta<1.e-7
            out.append(dict(dataset=d,train=len(y),pilot_abs_diff=delta,**r))
        v=pd.DataFrame(out[-len(pieces):])
        order=decisions.loc[d]
        assert (v.expected==100.).sum()==order.at_ceiling
        assert RECIPES[v.expected.to_numpy().argmax()]==order.pick
        states.append(dict(dataset=d,train=len(x),n_classes=len(classes),chosen=order.pick,
             minimum=v.linear_output.min(),maximum=v.linear_output.max(),mean_linear=v.linear_output.mean(),
             above_100=int(v.above.sum()),below_0=int(v.below.sum()),top_ties=order.max_ties,
             simultaneous_tie=int(order.at_ceiling>1),n_terms=v.log_n.mean()+v.log_per_class.mean(),
             static_terms=v[RAW].sum(axis=1).mean(),neighborhood=v.neighborhood.mean(),
             op_terms=v.operations.mean()+v.interactions.mean(),pilot_terms=v[SHORT].sum(axis=1).mean(),
             max_abs_diff=v.pilot_abs_diff.max()))
        print('verified',d,len(x),flush=True)
        del x
    raw=save(out,'18/expectation_terms','%.14g')
    time=save(states,'18/ceilings','%.14g')
    assert len(raw)==240 and len(time)==30
    print('violations',raw.above.sum(),raw.below.sum(),'max discrepancy',raw.pilot_abs_diff.max())
    print(time[time.simultaneous_tie==1].iloc[:,:12].round(3).to_string(index=False))


if __name__=='__main__':
    if 'worker' in sys.argv:
        go()
    else:
        guarded(__file__)
