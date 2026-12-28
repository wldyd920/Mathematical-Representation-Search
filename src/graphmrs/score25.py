"""Attach TEST truth only after verifying all precommitted train and prediction files."""
import numpy as np
import pandas as pd
from shared import WORK,OUT,save,table,shafile
from panel25 import PANEL,train,query,hashes,fields,file,label
from outer25 import METHODS,name
from verify25 import all_locked,read_frozen
from execute import compact
from inference import contrast


def truth(d,classes):
    pos={y:i for i,y in enumerate(classes)}
    labels=[label(row.rsplit(b':',1)[1]) for row in fields(file(d,'TEST'))]
    unknown=set(labels)-set(pos)
    if unknown:
        raise ValueError(f'{d}: {len(unknown)} unknown test class labels')
    return np.asarray([pos[y] for y in labels],dtype=int)


def history():
    dev=set()
    for d in table('20/sources').dataset:
        with np.load(WORK/'dev'/(d+'.npz'),allow_pickle=False) as f:
            dev.update(hashes(compact(f['x'])))
    return dev


def results(y,pred,excluded):
    assert y.shape==pred.shape==excluded.shape and len(y)>0
    ok=pred==y
    n=np.bincount(y)
    correct=np.bincount(y[ok],minlength=len(n))
    recall=correct[n>0]/n[n>0]
    return dict(n=len(y),hits=int(ok.sum()),accuracy=100*ok.mean(),
                balanced=100*recall.mean(),test_classes=int(sum(n>0)),
                novel_n=int(sum(~excluded)),novel_hits=int(ok[~excluded].sum()),
                novel_accuracy=100*ok[~excluded].mean() if not excluded.all() else np.nan)


def run():
    all_locked()
    dev=history()
    scores,checks,costs,change,byclass=[],[],[],[],[]
    other=set()
    for d in PANEL:
        predictions,sel,res=read_frozen(d)
        x,yi,classes,meta=train(d)
        q,m=query(d)
        a,b=hashes(x),hashes(q)
        train_set=set(a)
        keepout=np.fromiter((z in train_set for z in b),bool,count=len(b))
        shared_dev=(set(b)|train_set)&dev
        y=truth(d,classes)
        assert len(y)==len(predictions)==len(b)
        aux=int(d==PANEL[-1])
        maj=int(np.bincount(yi).argmax())
        checks.append(dict(dataset=d,auxiliary=aux,train=len(x),train_unique=len(train_set),
             test=len(q),test_unique=len(set(b)),cross_rows=keepout.sum(),
             distinct_exact_overlap=len(set(b)&train_set),seen_dev_inputs=len(shared_dev),
             seen_prior_outer_inputs=len((train_set|set(b))&other),
             test_dev_rows=sum(h in dev for h in b),
             majority_train_id=maj,majority_accuracy=100*(y==maj).mean(),
             train_classes=len(classes),test_classes=len(np.unique(y))))
        other.update(a);other.update(b)
        # Keep only the training-label ID for per-class recalls.
        tab=table(name(d,'forecasts'))
        fixed_cost=table(name(d,'design_cost')).set_index('method').design_seconds
        inn=table(name(d,'inner'))
        for method in METHODS+(['D_full'] if d==PANEL[0] else []):
            pred=predictions[method].to_numpy()
            key=method if method!='D_full' else 'D'
            feed=sel[sel.method==key]
            single=len(feed)==1
            program=feed.program.iloc[0] if single else 'vote'
            r=results(y,pred,keepout)
            expected=100*tab.loc[(tab.method==key)&(tab['rank']==1),'expected_accuracy'].item() if key in ('D','A','uniform') else np.nan
            scores.append(dict(dataset=d,auxiliary=aux,method=method,program=program,**r,
                          predicted_small=expected,expanded_abs_error=abs(expected-r['accuracy'])))
            for j in range(len(classes)):
                ids=(y==j)
                byclass.append(dict(dataset=d,method=method,class_id=j,train=int((yi==j).sum()),
                                     test=ids.sum(),hits=int((ids&(pred==y)).sum())))
            if method!='D':
                base=predictions.D.to_numpy()==y
                test=pred==y
                change.append(dict(dataset=d,method=method,identical=int(np.array_equal(pred,predictions.D)),
                          differences=int((pred!=predictions.D).sum()),only_D=int(sum(base&~test)),
                          only_other=int(sum(test&~base)),delta_D=100*(base.mean()-test.mean())))
            policy=key.split('_')[0]
            group=res[res.program.isin(feed.program)]
            design=float(fixed_cost.get(policy,0.))
            inner=inn.iloc[:0]
            if key.endswith(('_search','_vote')):
                shortlist=sel[sel.method==policy+'_vote'].program
                inner=inn[inn.program.isin(shortlist)]
                assert len(inner)==12
            fit=group.fit_seconds.sum()
            predict=group.predict_seconds.sum()
            peak=group.peak_rss.max()
            rows=group.train_rows.max()
            mb=group.matrix_bytes.max()/2**20
            if method=='D_full':
                extra=table(name(d,'sensitivity')).iloc[0]
                # Preparation processed train and query together. Do not claim an isolated fit time.
                fit=extra.fit+extra.elapsed_prepare_both
                predict=extra.predict
                peak=extra.peak_bytes
                rows=extra.n
                mb=np.nan
            costs.append(dict(dataset=d,auxiliary=aux,method=method,design=design,
                      inner_fits=len(inner),inner_small_fit=inner.fit.sum(),models=len(group),
                      max_training_rows=rows,fit=fit,predict=predict,max_matrix_mib=mb,
                      max_process_mib=peak/2**20,
                      summed_component_seconds=design+inner.fit.sum()+fit+predict))
        print('scored',d,len(y),'common projected rows',keepout.sum(),flush=True)
    metrics=save('25/metrics',scores)
    clean=save('25/overlap',checks)
    save('25/by_class',byclass)
    save('25/agreements',change)
    clock=save('25/costs',costs)
    print(clean[['dataset','cross_rows','seen_dev_inputs','seen_prior_outer_inputs']].to_string(index=False))
    primary=metrics[(metrics.auxiliary==0)&metrics.method.isin(METHODS)]
    assert len(primary)==8*len(METHODS)
    stats=primary.groupby('method')[['accuracy','balanced','novel_accuracy','expanded_abs_error']].mean()
    avg=clock[(clock.auxiliary==0)&clock.method.isin(METHODS)].groupby('method')[
             ['design','inner_small_fit','fit','predict','max_process_mib','summed_component_seconds']].median()
    report=save('25/summary',stats.join(avg.add_prefix('median_')).reset_index())
    print(report.iloc[:,:5].round(4).to_string(index=False))
    tests=[]
    for key in ['accuracy','balanced','novel_accuracy']:
        u=primary.pivot(index='dataset',columns='method',values=key).dropna()
        if not len(u):
            continue
        for a,b in [('D',m) for m in METHODS[1:]]+[('D_search','uniform_search'),('D_vote','uniform_vote')]:
            tests.append(dict(metric=key,left=a,right=b,**contrast(u[a],u[b])))
    save('25/contrasts',tests)


if __name__=='__main__':
    run()
