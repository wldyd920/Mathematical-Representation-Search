"""Small same-paper held-out match check. The source oracle is not used in training."""
from predict import np,pd,mean,group,paper,OUT,load,ci,BASE,save
from holdout import TASKS
from literature import CACHE,hashlib,requests
def get(k,url,sha):
    path=CACHE/(k+'.csv')
    if not path.exists():
        r=requests.get(url,timeout=45);r.raise_for_status()
        path.write_bytes(r.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    return path
def cluster(d):
    for token,alias in [('Phalan','hand'),('HandOutlines','hand'),('MixedShapes','Shapes'),
                        ('FetalECG','fetal'),('Pig','pig'),('SemgHand','semg'),('Worms','worm'),
                        ('Kitchen','device'),('ScreenType','device'),('Refrigeration','device'),
                        ('FiftyWords','words'),('WordSynonyms','words')]:
        if token in d:return alias
    return group(d)
def main():
    m,t=load()
    a=mean(t[BASE].values,m.group)
    po=paper()
    pg=[group(d) for d in po.index]
    b=mean(po.values,pg)
    names=[tag.split('_')[1]+{'raw':'','diff':'_DIFF','mix':'_MIX'}[tag.split('_')[0]] for tag in po.columns]
    data=get('meta','https://www.cs.ucr.edu/~eamonn/time_series_data_2018/DataSummary.csv','7fe2428588c5d513b88df2c480d71e25e4f113e8ad695e21ee2057dfac53c3ac')
    meta=pd.read_csv(data,usecols=['Name','Length','Train ','Class'],encoding_errors='replace').set_index('Name')
    ref=np.log(meta.loc[po.index].astype(float))
    excluded=set(map(cluster,list(m.index)+list(po.index)+list(TASKS)))
    results=[]
    for d in meta.index:
        if cluster(d) in excluded:continue
        try: x=np.log(meta.loc[d].astype(float))
        except ValueError:continue
        distance=(((ref-x)/ref.std())**2).sum(1)
        near=po.loc[distance.nsmallest(7).index].mean().values
        rows=dict(dataset=d,source=cluster(d),fixed='PPV_MIX ZC_MIX')
        for label,r in dict(A=a,B=b,C=a+b,near=near).items():
            rows[label]=' '.join(names[j] for j in np.argsort(-r,kind='stable')[:2])
        results.append(rows)
    pred=pd.DataFrame(results).set_index('dataset')
    path=get('oracle','https://raw.githubusercontent.com/ANR-MYEL/SelF-Rocket/0c7d18c791181a9b8817d420711b148eaf395cf7/results/Mean_perf_SR_UCR112_Oracle.csv','0f25d9dd8b6e30c7de1cfcdf857c737f3bd15f7628180cb8a83affc13a32512f')
    oracle=pd.read_csv(path,index_col='dataset')['BEST COMBINATION']
    assert len(oracle)==112 and oracle.index.is_unique
    expected=[d for d in oracle.index if cluster(d) not in excluded]
    assert set(expected)<=set(pred.index)
    pred=pred.loc[expected]
    assert set(oracle.loc[pred.index])<=set(names)
    for k in ('A','B','C','fixed','near'):
        hit=pd.Series([int(oracle[d] in v.split()) for d,v in pred[k].items()],index=pred.index)
        pred[k+'_hit']=hit
        z=hit.groupby(pred.source).mean()
        print(k,len(hit),len(z),hit.sum(),z.mean(),ci(z-2/15))
    pred['oracle']=oracle.loc[pred.index]
    print(pred.to_string())
    save(pred.reset_index(),'transfer')
if __name__=='__main__':main()
