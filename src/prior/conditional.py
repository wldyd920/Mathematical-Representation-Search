"""Transfer check on a separate collection of related tasks. No test-time tuning."""
from inputs import L,LM,LU,np,pd,labels,save,OUT,time,sys
from evaluate_prior import raw,reduce_training,EXCLUDE,Prior,overlap,metric,gc
from learn import family
from compare import source_table
from settings import K

def route(shape):
    n,c,length=shape
    return 'fixed' if c>=32 and n<4*c else 'prediction'

def conditional(d,model,i):
    x,b,m=raw(d,'TRAIN','l_sources')
    v,t,n=raw(d,'TEST','l_sources')
    assert set(t)<=set(b)
    truth=np.searchsorted(np.unique(b),t)
    r=dict(dataset=d,domain='multi' if d in LM else 'uni',group=family(d),train=len(x),test=len(v),
           channels=x.shape[1],length=x.shape[-1],overlap=overlap(x,v),missing=m+n)
    for how in np.roll(['fixed','prediction','conditional','full'],i%4):
        gc.collect()
        start=time.perf_counter()
        rule=route(x.shape) if how=='conditional' else how
        a,y=reduce_training(x,b)
        Y=labels(y)
        pre=time.perf_counter()-start
        scores,info,_,_=model.score(a,Y,v,K,rule)
        r[how]=metric(scores,truth)
        r[how+'_s']=info['core_s']+pre
        r[how+'_chosen']=info['chosen']
        if how=='conditional':
            r['path']=rule
            r['leading']=info['leading']
            critical=scores
        else:
            if how==route(x.shape):control=scores
    np.testing.assert_allclose(critical,control,atol=1e-9)
    print(d,r['path'],[round(r[z],2) for z in ('conditional','prediction','fixed','full')],flush=True)
    return r

def run(tag):
    model=Prior(EXCLUDE+list(L)+['FaceFour','Worms'])
    assert not set(model.sources)&set(L)
    rows=[]
    tasks=LM if tag=='multi' else LU
    for i,d in enumerate(tasks):
        row=conditional(d,model,i)
        row['sources']=len(model.sources)
        rows.append(row)
        save(rows,'l_'+tag)

def aggregate():
    rows=[];refs=[];summary=[]
    for tag in ('multi','uni'):
        ref=source_table(tag=='uni')
        group=pd.read_csv(OUT/('l_'+tag+'.csv'))
        for r in group.to_dict('records'):
            name=r['dataset'].removesuffix('_eq')
            s=ref.loc[name].dropna() if name in ref.index else pd.Series(dtype=float)
            for method,value in s.items():refs.append(dict(dataset=r['dataset'],source=name,method=method,accuracy=value))
            cnt=r['test']*s/100
            status='direct' if name==r['dataset'] else 'variant'
            if s.empty:status='missing'
            if ((cnt-cnt.round()).abs()>1.e-4).any():status='check-split'
            r.update(matching=status,methods=len(s),best=s.max(),gap=r['conditional']-s.max(),
                     leaders='|'.join(s.index[(s-s.max()).abs()<1.e-6]),
                     speed=r['full_s']/r['conditional_s'])
            rows.append(r)
    data=pd.DataFrame(rows)
    assert list(data.dataset)==list(L)
    for scope,z in [('all',data),('multi',data[data.domain=='multi']),('uni',data[data.domain=='uni'])]:
        for control in ['prediction','fixed','full']:
            diff=z.conditional-z[control]
            summary.append(dict(scope=scope,control=control,n=len(z),conditional=z.conditional.mean(),
                   other=z[control].mean(),gain=diff.mean(),median_speed=(z[control+'_s']/z.conditional_s).median(),
                   wins=(diff>1.e-6).sum(),ties=(abs(diff)<=1.e-6).sum(),losses=(diff< -1.e-6).sum()))
    save(data,'l_comparison');save(refs,'l_public');save(summary,'l_summary')
    print(data[['dataset','path','conditional','best','gap','speed','matching']].round(3).to_string(index=False))
    print(pd.DataFrame(summary).round(3).to_string(index=False))
if __name__=='__main__':
    for command in sys.argv[1:]:
        if command in ('multi','uni'):run(command)
        elif command=='report':aggregate()
        else:raise ValueError('Expected one of multi, uni or report')
