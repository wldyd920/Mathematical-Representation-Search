"""Post-hoc context for all 11C tasks, using one pinned reference repository."""
from multi_compare import VERSION,TEST,OUT,pd,np,requests,hashlib,save
METHODS="""1NN-DTW Arsenal CIF-500 CIF Catch22 ConvTran DisjointCNN-Aeon DisjointCNN DrCIF-500 DrCIF Dummy FreshPRINCE H-InceptionTime HC2 LITETime-MV LiteTIME MRHydra MUSE PatchMTSC QUANT RDST RIST ROCKET STC STSF Summary TDE TS2Vec TSF TimesNet TimesURL XCM""".split()
def main():
    raw=pd.read_csv(OUT/'multi.csv').set_index('dataset')
    refs=pd.DataFrame(index=raw.index)
    sources=[]
    for name in METHODS:
        url=f'https://raw.githubusercontent.com/aeon-toolkit/multiverse/{VERSION}/results/multiverse/{name}/{name}_accuracy.csv'
        file=TEST/('ref-'+name+'.csv')
        if not file.exists():
            r=requests.get(url,timeout=45);r.raise_for_status()
            file.write_bytes(r.content)
        ref=pd.read_csv(file,index_col=0)
        refs[name]=pd.to_numeric(ref['0'],errors='coerce')*100
        refs.loc[~refs[name].between(0,100),name]=np.nan
        sources.append(dict(method=name,url=url,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),coverage=refs[name].count()))
    path=OUT/'multi_sources.csv'
    if path.exists():assert sources==pd.read_csv(path).to_dict('records')
    save(sources,'multi_sources')
    rows=[]
    for d,a in refs.iterrows():
        m=raw.loc[d,'MRS']
        a=a.dropna()
        rows.append(dict(dataset=d,available=len(a),mrs=m,best=a.max(),
           leaders=' + '.join(a[abs(a-a.max())<1e-6].index),rank=1+(a>m+1.e-6).sum(),
           equal=(abs(a-m)<1.e-6).sum(),delta=m-a.max()))
    save(rows,'multi_ranks')
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print('Full coverage methods',refs.dropna(axis=1).shape[1])
    print(refs.dropna(axis=1).mean().sort_values(ascending=False).head())
if __name__=='__main__':main()
