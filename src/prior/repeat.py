"""Confirm earlier timing claims using alternating order and uncached transforms."""
from inputs import OUT,pd,np,save
from bench import data,run_model,metric
from transfer import fixed
import time,gc
def main():
    rows=[]
    for d in ('ButtonPress','Heartbeat'):
        x,y,v,t=data(d,'transfer')
        prior=pd.read_csv(OUT.parent/'11d-h/transfer.csv').set_index('dataset').loc[d]
        for rep in range(3):
            order=['fixed','full'] if (rep+(d=='Heartbeat'))%2==0 else ['full','fixed']
            r=dict(dataset=d,rep=rep,first=order[0])
            for method in order:
                gc.collect()
                start=time.perf_counter()
                if method=='full':
                    scores=run_model(d,x,y,v)[0]['F']
                else:
                    scores=fixed(x,y,v)[0]['triple'][0]
                r[method+'_s']=time.perf_counter()-start
                r[method+'_acc']=metric(scores,t)
                assert abs(r[method+'_acc']-prior['F' if method=='full' else 'triple'])<1e-6
            r['ratio']=r['full_s']/r['fixed_s']
            rows.append(r)
            print(d,rep,round(r['ratio'],2),flush=True)
    save(rows,'repeat')
    print(pd.DataFrame(rows).groupby('dataset').median(numeric_only=True))
if __name__=='__main__':main()
