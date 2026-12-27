"""Protocol-specific matched means. Repetitions do not increase the source count."""
import numpy as np
import pandas as pd
from sources import hashes
from tasks import save,digest
from splits18 import gate,labels,split,ts_table,local,OUT,UCR,UEA
from score18 import rd
from public_scores import references
from stats_mrs import contrast


def read_count(x,n,tol):
    p=np.array(x,dtype=float)
    assert p.shape==(30,)
    c=np.rint(p*n)
    status=bool(np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and tol*n<.5 and
                np.max(abs(p-c/n))<=tol)
    return (100*c/n if status else p*100),status


def predictions(q):
    for r in rd('repeat_sha256').itertuples():
        assert hashes(OUT/r.file)[0]==r.sha256
    checks=rd('split_checks').set_index(['dataset','protocol','resample'])
    folds=rd('repeat_predictions')
    assert len(checks)==len(folds) and checks.index.is_unique
    assert not folds.duplicated(['dataset','protocol','resample']).any()
    base=rd('predictions')
    out=[]
    for d,rows in folds.groupby('dataset',sort=False):
        y,n,_=labels(d)
        for r in rows.itertuples():
            i,j=split(d,r.resample,y,n,r.protocol)
            check=checks.loc[(d,r.protocol,r.resample)]
            assert digest(y)==check.pooled_yhash and digest(y[i])==check.training_only
            assert digest(i)==check.train_hash==r.train_hash and digest(j)==check.test_hash==r.test_hash
            pred=np.fromstring(r.predictions,sep=' ',dtype=np.int32)
            assert pred.shape==j.shape and digest(pred)==r.hash
            count=int((pred==y[j]).sum())
            accuracy=100*count/len(j)
            if not r.resample:
                assert np.array_equal(pred,base[base.dataset==d].mrs.to_numpy(np.int32))
                assert abs(accuracy-q.loc[d,'mrs'])<1.e-7
            out.append(dict(dataset=d,group=r.group,protocol=r.protocol,resample=r.resample,
                        train=n,test=len(j),hits=count,mrs=accuracy,recipe=r.recipe,estimate=r.estimate,
                        absolute=abs(accuracy-r.estimate),seconds=r.total_s))
    return pd.DataFrame(out)


def get_tiger(d,table,n):
    name=d if d in table.index else local(d)
    assert name in table.index
    vals=table.loc[name,[str(i) for i in range(30)]].to_numpy(float)
    result,passed=read_count(vals,n,5.0001e-7)
    return result,passed,name


def get_ts(d,table,n,field):
    s=table[table.dataset==local(d)].sort_values('resample')
    assert np.array_equal(s['resample'].values,np.arange(30))
    return read_count(s[field].values,n,5.0001e-7)


def aggregate(q,p):
    refs=references()
    t1=ts_table(False)
    t2=ts_table(True)
    identity=rd('split_summary').set_index('dataset')
    versions=rd('version_check').groupby('dataset').verified_metadata.all()
    results=[];means=[];others=[]
    for (d,style),g in p.groupby(['dataset','protocol'],sort=False):
        g=g.sort_values('resample').copy()
        assert np.array_equal(g['resample'].to_numpy(),np.arange(30))
        uni=d in UCR
        task=q.loc[d];n=int(task.test)
        same=identity.loc[d]
        comparison=[]
        # TIGER uses supplied train order and the sorted test complement.
        if style=='tiger':
            for m in ['TIGER','KG-MTP']:
                v,exact,name=get_tiger(d,refs[('uv',m)],n)
                label='supplied' if name==d else 'supplied-alias'
                comparison.append((m,v,exact,label,m=='TIGER'))
            for (scope,method),df in refs.items():
                if scope!='uv' or method in ['TIGER','KG-MTP']:
                    continue
                name=d if d in df.index else local(d)
                if name not in df.index:
                    continue
                keys=[str(i) for i in range(30)]
                v,ok=read_count(df.loc[name].reindex(keys).values,n,5.0001e-7)
                if not ok:
                    continue
                gen='java' if d in UCR[:2] else 'python'
                valid=int(same[gen+'_set'])==29 and not (method=='PF' and gen=='python')
                others.append(dict(dataset=d,method=method,reference=name,generator=gen,
                        membership='compatible' if valid else 'unconfirmed',accuracy=v.mean(),
                        mrs=g.mrs.mean(),gap=g.mrs.mean()-v.mean()))
        elif style!='python':
            raise ValueError(style)
        if (style=='python' or same.python_set==29) and same.ts_icl=='shape':
            field='auto' if uni else 'auto_cov'
            v,exact=get_ts(d,t1 if uni else t2,n,field)
            comparison.append(('TS-ICL-v2-'+field,v,exact,
                    'stratified' if style=='python' else 'stratified-membership',not uni))
        assert len(comparison)>0,d
        for method,v,ok,protocol,primary in comparison:
            h=g.copy()
            h['reference']=method
            h['external']=v
            h['gap']=h.mrs-v
            h['count_valid']=ok
            h['alignment']=protocol
            h['release_verified']=bool(versions.loc[d])
            h['primary']=primary
            results.append(h)
            a=h.gap.to_numpy()
            changed=h.recipe!=h.recipe.iloc[0]
            means.append(dict(dataset=d,group=task.group,kind='UCR' if uni else 'UEA',protocol=style,
                reference=method,primary=primary,alignment=protocol,count_valid=ok,
                release_verified=bool(versions.loc[d]),n=len(h),test=n,default=h.mrs.iloc[0],reported_default=v[0],
                original_gap=a[0],mrs=h.mrs.mean(),reference_mean=v.mean(),delta=a.mean(),
                relative_pct=100*a.mean()/v.mean() if v.mean() else None,median=np.median(a),minimum=a.min(),maximum=a.max(),
                sd=h.mrs.std(),wins=int((a>1.e-7).sum()),ties=int((abs(a)<=1.e-7).sum()),losses=int((a<-1.e-7).sum()),
                drift=h.mrs.mean()-h.mrs.iloc[0],no_original=a[1:].mean(),mae=h.absolute.mean(),
                choices=h.recipe.nunique(),other_than_original=int(changed.sum()),modal=h.recipe.mode().iloc[0]))
    long=save(pd.concat(results,ignore_index=True),'18/repeats','%.14g')
    panel=save(means,'18/repeat_means','%.14g')
    save(others,'18/repeat_other','%.14g')
    primary=panel[panel.primary]
    assert set(primary.dataset)==set(UCR+UEA) and len(primary)==14
    checks=[]
    for unit in ['UCR','UEA']:
        g=primary[primary.kind==unit]
        included=g[g.count_valid&g.release_verified]
        for mode,z in [('count_and_release',included),('same_name',included[included.alignment!='supplied-alias'])]:
            if not len(z):
                continue
            for name,l,r in [('original','default','reported_default'),('all30','mrs','reference_mean')]:
                stats=contrast(z,l,r)
                checks.append(dict(kind=unit,scope=mode,version=name,mrs=z[l].mean(),
                               external=z[r].mean(),**stats))
    table=save(checks,'18/repeat_summary','%.14g')
    print('primary fold pairs',long.primary.sum(),'supplementary fold pairs',(~long.primary).sum())
    print(primary[['dataset','count_valid','default','mrs','reference_mean','original_gap','delta','wins','ties','losses']].round(3).to_string(index=False))
    print(table[['kind','scope','version','groups','group_mean','low','high','sign_p']].round(3).to_string(index=False))


if __name__=='__main__':
    table=gate()
    aggregate(table,predictions(table))
