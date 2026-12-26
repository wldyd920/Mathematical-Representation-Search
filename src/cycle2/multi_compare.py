"""External references for 11C. Keep these descriptive comparisons separate."""
from multi import pd,np,OUT,TEST,hashlib,ci,save
import requests
VERSION='adc21c11e42c32ab981f7edb2b0d45e1a38f812a'
DIGEST={'HC2':'5d85c9f6f6b163fd4f13fde7514936dfb0901d0ed9e498e84978853cfc3a24cd',
        'MRHydra':'ee0faed2da937160dd26ea1db98f1872086c67f97348b868b13a5fe34036831c'}
def main():
    df=pd.read_csv(OUT/'multi.csv').set_index('dataset')
    assert len(df)==12 and df.index.is_unique
    for name,sha in DIGEST.items():
        p=TEST.parent/'mrs2-literature'/('uea'+name+'.csv')
        if not p.exists():
            url=f'https://raw.githubusercontent.com/aeon-toolkit/multiverse/{VERSION}/results/multiverse/{name}/{name}_accuracy.csv'
            response=requests.get(url,timeout=45)
            response.raise_for_status();p.parent.mkdir(exist_ok=True)
            p.write_bytes(response.content)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        df[name]=pd.read_csv(p,index_col=0)['0']*100
        assert df[name].between(0,100).all()
        r=df[name]*df.test/100
        print(name,'test size consistency',abs(r-r.round()).max())
    save(df.reset_index(),'multi_compare')
    print(df[['MRS','B11multi','HC2','MRHydra','overlap']].round(2).to_string())
    result=[]
    for key in ['MRS','B11multi','narrow','all','HC2','MRHydra']:
        z=df.MRS-df[key];lo,hi=ci(z)
        result.append(dict(method=key,accuracy=df[key].mean(),mrs_gain=z.mean(),low=lo,high=hi,
                          wins=sum(z>1e-6),ties=sum(abs(z)<=1e-6),losses=sum(z< -1e-6)))
    save(result,'multi_summary')
    print(pd.DataFrame(result).round(4).to_string(index=False))
if __name__=='__main__':main()
