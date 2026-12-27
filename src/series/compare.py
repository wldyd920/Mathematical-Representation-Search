"""Compare actual accuracies to checksummed public default-split rows."""
from dataio import ROOT,OUT,CACHE,pd,np,save,hashlib,requests,sys
from concurrent.futures import ThreadPoolExecutor

def source_table(uni):
    meta=pd.read_csv(ROOT/('results/phase11/reference_sources.csv' if uni else 'results/cycle2/multi_sources.csv'))
    def read(r):
        ref=CACHE.parent/'mrs2-independent'/(('' if uni else 'ref-')+r.method+'.csv')
        if not ref.exists():
            ref=CACHE/(('ucr-' if uni else 'multi-')+r.method+'.csv')
            if not ref.exists():
                a=requests.get(r.url,timeout=90);a.raise_for_status()
                assert hashlib.sha256(a.content).hexdigest()==r.sha256
                ref.write_bytes(a.content)
        assert hashlib.sha256(ref.read_bytes()).hexdigest()==r.sha256
        return pd.read_csv(ref,index_col=0)['0'].rename(r.method)*100
    with ThreadPoolExecutor(2) as pool:
        return pd.concat(list(pool.map(read,meta.itertuples())),axis=1)

def intervals(delta):
    groups={}
    for d,gain in delta.items():
        group='SCP' if d.startswith('SelfRegulationSCP') else d
        groups.setdefault(group,[]).append(gain)
    val=np.array([sum(v) for v in groups.values()])
    count=np.array([len(v) for v in groups.values()])
    ix=np.random.default_rng(1107).integers(len(val),size=(10000,len(val)))
    return np.quantile(val[ix].sum(1)/count[ix].sum(1),[.025,.975])

def compare(tag,uni=False):
    df=pd.read_csv(OUT/(tag+'.csv')).set_index('dataset')
    src=source_table(uni)
    names=[d.removesuffix('_eq') for d in df.index]
    ref=src.loc[names].set_axis(df.index)
    counts=ref.mul(df.test/100.,axis=0)
    mismatch=(counts-counts.round()).abs()>1e-4
    assert not (ref.isna().all(1)).any()
    tab=df[['test','overlap','C','F']].copy()
    tab['methods']=ref.count(axis=1)
    tab['incompatible_counts']=mismatch.sum(1)
    tab['alias']=df.index.str.endswith('_eq')
    tab['best']=ref.max(axis=1)
    tab['leaders']=['|'.join(row.index[(row-row.max()).abs()<1.e-6]) for d,row in ref.iterrows()]
    tab['gap']=tab.F-tab.best
    tab['rank']=ref.sub(tab.F,axis=0).gt(1.e-6).sum(1)+1
    tab['ties']=ref.sub(tab.F,axis=0).abs().lt(1.e-6).sum(1)
    tab['gain']=tab.F-tab.C
    print(tab[['F','gain','rank','best','gap','methods','incompatible_counts','leaders']].round(3).to_string())
    save(tab.reset_index(),tag+'_comparison')
    save(ref.reset_index(),tag+'_reference')
    common=ref.dropna().index
    summary=[]
    for name,s in pd.concat([df[[c for c in 'BCDEF' if c in df]],ref],axis=1).items():
        g=(df.F-s).dropna()
        summary.append(dict(method=name,tasks=len(g),mean=s.mean(),paired_F=df.F[g.index].mean(),
                           win=(g>1e-6).sum(),tie=(g.abs()<=1e-6).sum(),loss=(g<-1e-6).sum(),
                           complete_n=len(common),complete_mean=s.loc[common].mean()))
    sums=pd.DataFrame(summary).sort_values('complete_mean',ascending=False)
    save(sums,tag+'_summary')
    print(sums.head(4).round(3).to_string(index=False))
    print(tab[['C','F','best','gain','overlap']].mean())
    if tag=='g':
        a=tab.gain
        low,high=intervals(a)
        print('CI',low,high,'omitting',a.idxmax(),a.drop(a.idxmax()).mean())
        save([dict(mean=a.mean(),lo=low,hi=high,omit=a.idxmax(),remaining=a.drop(a.idxmax()).mean(),
                   passed=(a.mean()>=.5 and low>0))],'g_interval')

if __name__=='__main__':
    for tag in sys.argv[1:]:compare(tag,tag=='u')
