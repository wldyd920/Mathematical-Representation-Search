"""Secondary cross-check of original-split results, separate from the locked ledger.

Model selection must not import this module. A matching name and sample count
alone cannot establish identical data, evaluation, preprocessing or budget.
"""
from public_scores import REF,RES,hashes,requests,np,pd
from tasks import save,sys

GITHUB='https://raw.githubusercontent.com/'
FILES={
    'quant':('angus924/quant','f3907f7e531b6a304e3c54310869a0023a9e0fd6','results/accuracy_resamples_ucr142.csv'),
    'tsicl':('edf-lab/ts-icl','8eb749aaa587a61f4ab84634c1b73aef0d558844','bench/ucr/reference/tsicl_v2_ucr_30_resamples.csv'),
    'masht':('joschac/masht','df5314b7d55dc7199e669c18be5f7e19b5496230','results/multiverse_results.csv'),
    'cadence':('onisa-jr/CADENCE','5a6a4109c627c3ecbd05c5a3f6940377d1e6e2d7','results/{dataset}_results.csv')}


def read(name,meta,dataset=''):
    repo,sha,path=FILES[name]
    path=path.format(dataset=dataset)
    url=GITHUB+repo+'/'+sha+'/'+path
    fn=REF/(name+'-'+path.split('/')[-1])
    if not fn.exists():
        r=requests.get(url,timeout=70)
        if r.status_code==404 and name=='cadence':
            return None
        r.raise_for_status()
        fn.write_bytes(r.content)
    meta.append(dict(source=name,url=url,sha256=hashes(fn)[0]))
    return pd.read_csv(fn)


def alias(d):
    return d.removesuffix('_nmv').removesuffix('_eq')


def collect(phase):
    assert phase in ('12','18')
    data=pd.read_csv(RES/(phase+'/test_comparison.csv'))
    sources=[]
    q=read('quant',sources).set_index('dataset')
    t=read('tsicl',sources).query('resample==0').set_index('dataset')
    m=read('masht',sources).query("Method=='Masht' and Data_Source=='this_work'").set_index('Dataset')
    assert q.index.is_unique and t.index.is_unique and m.index.is_unique
    external=[]
    for row in data.itertuples():
        d=row.dataset
        def add(other,model,value,condition,count=None):
            # The author files round these fractions to six places. Retain
            # the original value and infer a hit count only when unique.
            tol=5.0001e-7 if model in ('QUANT-authors','TS-ICL-v2-auto') else 1.e-9
            integer=int(round(value*row.test))
            attainable=abs(value-integer/row.test)<=tol and tol*row.test<.5
            assert 0<=value<=1
            revision=d=='BenzeneConcentration_disc_nmv'
            if (count is not None and count!=row.test) or not attainable:
                condition='check-test-count'
            elif revision:
                condition='check-version'
            ok=not condition.startswith('check')
            external.append(dict(dataset=d,matched=other,method=model,reported_fraction=value,
                                 unique_hits=integer if ok else None,accuracy=100*integer/row.test if ok else 100*value,n_test=row.test,
                                 reported_n=count,condition=condition,default_split=0))
        if row.channels==1:
            dq=d.replace('_eq','Eq').replace('_nmv','Nmv').replace('_disc','Discrete')
            if dq in q.index:
                add(dq,'QUANT-authors',float(q.loc[dq,'0']),'supplemental-name' if dq!=d else 'supplemental')
            name=alias(d)
            if name in t.index:
                a=t.loc[name]
                add(name,'TS-ICL-v2-auto',float(a.auto),'pretrained' if d==name else 'pretrained-alias',int(a.n_test))
            a=read('cadence',sources,name)
            if a is not None:
                b=a.loc[a.seed==0]
                assert len(b)==1 and b.split_type.iloc[0]=='Original Library'
                add(name,'CADENCE',float(b.accuracy.iloc[0]),'supplemental' if d==name else 'alias',int(b.test_n.iloc[0]))
        elif d in m.index:
            add(d,'Masht',float(m.loc[d,'Accuracy']),'pretrained-Multiverse')
    ext=save(external,phase+'/other_scores')
    save(sources,phase+'/other_sources')
    original=pd.read_csv(RES/(phase+'/test_public.csv')).rename(columns={'status':'condition'})
    combine=pd.concat([original[['dataset','method','accuracy','condition']],ext],ignore_index=True)
    assert len(combine) and combine.accuracy.between(0,100).all()
    z=combine[~combine.condition.str.startswith('check') & (combine.condition!='partial')]
    out=[]
    for row in data.itertuples():
        y=z[z.dataset==row.dataset]
        highest=y.accuracy.max()
        top=y.loc[abs(y.accuracy-highest)<1.e-6]
        score=row.mrs12 if phase=='12' else row.mrs
        out.append(dict(dataset=row.dataset,pool=row.pool,primary=score,direct=row.best,expanded=highest,
                 comparison_rows=len(y),difference=score-highest,
                 methods='|'.join(top.method),matching='|'.join(top.condition)))
    q=save(out,phase+'/expanded_scores')
    print(q[q.difference>=-1.e-6][['dataset','primary','expanded','methods']].round(3).to_string(index=False))
    print(ext.groupby('method').size())


if __name__=='__main__':
    collect(sys.argv[1])
