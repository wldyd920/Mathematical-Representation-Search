"""Measure fit and prediction independently. Each trial uses a fresh Python process."""
from inputs import pd,np,sys,ROOT,OUT,time,save,json,UNI
from routed import RoutedSearch
from series_model import SeriesSearch
from evaluate_prior import raw
from mix import peak
import subprocess,gc

CASES=['BirdChicken','IRDS-EFL','EOGHorizontalSignal']
def trial(d,which,rep):
    x,y,_=raw(d,'TRAIN');v,t,_=raw(d,'TEST')
    gc.collect()
    a=time.perf_counter()
    model=SeriesSearch() if which=='legacy' else RoutedSearch()
    b=time.perf_counter()
    model.fit(x,y)
    c=time.perf_counter()
    pred=model.predict(v)
    e=time.perf_counter()
    acc=np.mean(pred==t)*100.
    high=peak()
    source=pd.read_csv(OUT/('uni.csv' if d in UNI else 'multi.csv')).set_index('dataset')
    assert abs(source.loc[d,which]-acc)<1.e-6
    return dict(dataset=d,method=which,rep=int(rep),accuracy=acc,setup_s=b-a,fit_s=c-b,
                inference_s=e-c,total_s=e-a,peak_MiB=high)

if __name__=='__main__':
    if len(sys.argv)>1:
        print(json.dumps(trial(*sys.argv[1:])))
    else:
        result=[]
        for d in CASES:
            for rep in range(3):
                methods=['prediction','legacy']
                if rep%2:methods.reverse()
                for m in methods:
                    raw_output=subprocess.check_output([sys.executable,__file__,d,m,str(rep)],text=True)
                    row=json.loads(raw_output.strip())
                    result.append(row)
                    print(d,rep,m,round(row['fit_s'],3),flush=True)
                    save(result,'engineering')
        print(pd.DataFrame(result).groupby(['dataset','method']).median().round(3))
