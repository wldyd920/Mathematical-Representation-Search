"""Post-screen overlap audit with archived evaluations prior to the 12-18 cycle.

Only seven prior TEST files were present among development tasks having a
compatible projected shape. No labels from these old files are used.
"""
from collections import defaultdict
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from tasks import ROOT,lines,hashes,_path,save,digest,truth
from lock18 import verify
from score18 import rd
from stability18 import guarded

OLD={
    'ItalyPowerDemand':('phase03/sources','mrs-public-phase03-v1'),
    'MoteStrain':('phase03/sources','mrs-public-phase03-v1'),
    'Rock':('phase11/sources','mrs-public-phase03-v1'),
    'Chinatown':('phase11/sources','mrs-public-phase03-v1'),
    'Mallat':('cycle2/held_files','mrs2-independent'),
    'Phoneme':('11d-h/u_sources','mrs-de'),
    'AppliancesEnergy_disc':('11d-h/g_sources','mrs-de'),
}
SPECIAL='MelbournePedestrian_nmv'
FIXED='wide_radial_C'


def older(name,partition):
    source,folder=OLD[name]
    key=name+'_'+partition+'.ts'
    table=pd.read_csv(ROOT/('results/'+source+'.csv')).set_index('file')
    p=Path(tempfile.gettempdir())/folder/key
    assert hashes(p)[0]==table.at[key,'sha256']
    return p


def features(p):
    raw=[];seen=[]
    for content,_ in lines(p):
        chunks=content.split(':')
        x=np.stack([np.fromstring(c.replace('?','nan'),sep=',') for c in chunks])
        x[x==0]=0.
        x[np.isnan(x)]=np.nan
        raw.append(digest(x))
        y=x[np.linspace(0,len(x)-1,min(24,len(x)),dtype=int)]
        for j in range(len(y)):
            if np.isfinite(y[j]).all():
                continue
            valid=np.flatnonzero(np.isfinite(y[j]))
            y[j]=np.interp(np.arange(y.shape[1]),valid,y[j,valid]) if len(valid) else 0.
        if y.shape[-1]>2048:
            y=y[:,np.linspace(0,y.shape[-1]-1,2048,dtype=int)]
        assert y.shape[-1]>=10
        seen.append(digest(np.round(y,7)))
    return np.array(raw),np.array(seen)


def check_sensor():
    # Independent of both hashes and the numerical projection: compare 24 counts directly.
    def raw(p):
        result={}
        for values,label in lines(p):
            key=tuple(map(float,values.split(',')))
            assert len(key)==24 and key not in result
            result[key]=label.strip()
        return result
    parts=['TRAIN','TEST']
    a,b=[raw(older('Chinatown',i)) for i in parts]
    x,y=[raw(_path('sealed',SPECIAL,i)) for i in parts]
    assert len(a)==20 and len(b)==343 and not set(a)&set(b)
    assert not set(x)&set(y)
    assert set(a|b)=={k for k,v in (x|y).items() if v=='7'}
    assert [[len(set(u)&set(v)) for v in (a,b)] for u in (x,y)]==[[7,112],[13,231]]


def compare():
    verify()
    check_sensor()
    old=rd('exposure_pairs')
    earlier=old[old.other_role.isin(['fit','calibration','excluded'])]
    assert set(earlier.other)==set(OLD)|{'AsphaltRegularityUni_eq'}
    inputs=rd('inputs').set_index('dataset')
    data=rd('predictions')
    main=rd('test_comparison').query('pool=="sealed"')
    mapping=defaultdict(set)
    for r in earlier.itertuples():
        if r.other in OLD:
            mapping[r.dataset].add(r.other)
    logs=[];scores=[]
    prior={(d,'TEST'):features(older(d,'TEST')) for d in OLD}
    prior['Chinatown','TRAIN']=features(older('Chinatown','TRAIN'))
    for name,friends in sorted(mapping.items()):
        for part in ['TRAIN','TEST']:
            full,processed=features(_path('sealed',name,part))
            mask=np.zeros(len(full),dtype=bool)
            assert len(full)==inputs.at[name,part.lower()]
            for d in sorted(friends):
                for label in (['TEST','TRAIN'] if d=='Chinatown' else ['TEST']):
                    x,y=prior[d,label]
                    hit=np.isin(full,x)
                    post=np.isin(processed,y)
                    mask|=hit|post
                    logs.append(dict(dataset=name,partition=part,rows=len(full),
                        historical=d,part=label,count=len(x),raw=hit.sum(),post=post.sum(),
                        raw_only=np.sum(hit&~post),projected_only=np.sum(post&~hit)))
            if part!='TEST':
                continue
            tr=sorted({s.strip().lower() for _,s in lines(_path('sealed',name,'TRAIN'))})
            y=np.array([tr.index(v) for v in truth(name)])
            q=data[data.dataset==name].sort_values('case')
            assert len(q)==len(y)==len(mask) and (~mask).any()
            for m in ['mrs',FIXED,'direct']:
                h=q[m].values==y
                s=main.set_index('dataset').loc[name]
                assert h.sum()==s[m+'_correct']
                scores.append(dict(dataset=name,method=m,total=len(h),removed=mask.sum(),
                        classes=len(set(y)),affected_classes=len(set(y[mask])),
                        kept_classes=len(set(y[~mask])),remaining=(~mask).sum(),all_hits=h.sum(),kept_hits=h[~mask].sum(),
                        original=100*h.mean(),kept=100*h[~mask].mean(),
                        effect=100*(h[~mask].mean()-h.mean())))
    r=save(logs,'18/history_pairs')
    v=save(scores,'18/history_tasks','%.14g')
    assert set(OLD)==set(r.historical)
    early=r[(r.part=='TRAIN')&(r.dataset==SPECIAL)]
    assert sorted(early.raw)==[7,13] and (early.raw==early.post).all()
    rows=[]
    for m,a in v.groupby('method'):
        b=main.set_index('dataset')[m]
        c=b.copy()
        c.loc[a.dataset]=a.kept.values
        rows.append(dict(method=m,n=len(c),removed=a.removed.sum(),original=b.mean(),kept=c.mean(),
                         effect=c.mean()-b.mean()))
    print(r[(r.raw+r.post)>0].to_string(index=False))
    print(save(rows,'18/history_summary','%.14g').to_string(index=False))


if __name__=='__main__':
    import sys
    if 'worker' in sys.argv:
        compare()
    else:
        guarded(__file__)
