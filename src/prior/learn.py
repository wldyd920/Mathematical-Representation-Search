"""Learn to rank entire operator families using previously seen training partitions."""
from inputs import OUT,ROOT,np,pd,save,read,IDS,G,T,U,H,hashlib,time
from bank import manifests,fetch,read as read1,group as u_group
from holdout import TEST,TASKS as HELD
from operators import labels
from library import NAMES,sample,build,sketch
from compose import ALPHAS,solve_grid
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

def family(d):
    for prefix in ('IRDS','KINECAL','KIMORE','UIPRMD','Asphalt','Beijing','SCP','SelfRegulation','Bone',
                   'ToeSegmentation','Lightning','DistalPhalanx','UWave','Cricket','Pig','SemgHand',
                   'GunPoint','InsectEPG','Shape','Sony','Freezer','MiddlePhalanx','ProximalPhalanx'):
        if d.startswith(prefix):return prefix
    return u_group(d)

def archive():
    for tag,tasks in [('dev',IDS),('g',G),('h',H),('u',U),('transfer',T)]:
        for name in tasks:
            yield name,lambda d=name,k=tag:read(d,'TRAIN',k)
    for r in manifests().itertuples():
        yield r.file[:-9],lambda r=r:fetch(r)
    ref=pd.read_csv(ROOT/'results/cycle2/held_files.csv').set_index('file')
    for name in HELD:
        def load(d=name):
            f=TEST/(d+'_TRAIN.ts')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==ref.loc[f.name,'sha256']
            return read1(f)
        yield name,load

def quality(risk):
    loss=np.array(risk)
    scale=max(np.median(loss)-loss.min(),1.e-8)
    return .5*(1-(rankdata(loss)-1)/(len(loss)-1))+.5*np.exp(-(loss-loss.min())/scale)

def teacher():
    out=[]
    for d,load in archive():
        x,y=load()
        if x.ndim==2:x=x[:,None,:]
        y=labels(y)
        assert len(x)==len(y) and np.isfinite(x).all()
        start=time.perf_counter()
        meta=sketch(x,y)
        ix=sample(y,144)
        a,b=x[ix],y[ix]
        costs=[];risks=[]
        for name in NAMES:
            st=time.perf_counter()
            g=build(name,a,a[:1])
            risk=min(solve_grid(z.k,b,ALPHAS)[0] for z in (g,g.rbf()))
            risks.append(risk)
            costs.append(time.perf_counter()-st)
        q=quality(risks)
        for i,name in enumerate(NAMES):
            out.append(dict(dataset=d,group=family(d),channels=x.shape[1],train=len(y),profile_n=len(a),
                            op=name,risk=risks[i],quality=q[i],teacher_s=costs[i],
                            **{f'x{j}':n for j,n in enumerate(meta[i])}))
        print(d,NAMES[np.argmin(risks)],round(time.perf_counter()-start,2),flush=True)
    save(out,'history')

def forest():
    return ExtraTreesRegressor(n_estimators=160,min_samples_leaf=3,max_features=.55,random_state=1109,n_jobs=1)

def design(df):
    return df.filter(regex='^x[0-9]+$').to_numpy()

def grouped():
    frame=pd.read_csv(OUT/'history.csv')
    assert frame.dataset.nunique()*len(NAMES)==len(frame)
    frame['prediction']=np.nan
    frame['fixed']=np.nan
    for i,(a,b) in enumerate(GroupKFold(n_splits=8).split(frame,groups=frame.group)):
        tr=frame.iloc[a]
        va=frame.iloc[b]
        assert not set(tr.group)&set(va.group)
        model=forest().fit(design(tr),tr.quality)
        frame.loc[b,'prediction']=model.predict(design(va))
        frame.loc[b,'fixed']=va.op.map(tr.groupby('op').quality.mean())
        frame.loc[b,'fold']=i
    rows=[]
    for d,t in frame.groupby('dataset',sort=False):
        for rule in ['prediction','fixed']:
            ordered=t.sort_values(rule,ascending=False,kind='stable')
            for k in [1,2,3,4,5,6]:
                q=ordered.iloc[:k]
                rows.append(dict(dataset=d,group=t.group.iloc[0],fold=int(t.fold.iloc[0]),
                    channels=t.channels.iloc[0],rule=rule,k=k,selected='|'.join(q.op),
                    top=int(q.risk.min()==t.risk.min()),regret=(q.risk.min()-t.risk.min())/t.risk.mean(),
                    best_quality=q.quality.max(),budget=q.teacher_s.sum()/t.teacher_s.sum()))
    save(rows,'cv')
    print(pd.DataFrame(rows).groupby(['rule','k'])[['top','regret','budget']].mean().round(4))
if __name__=='__main__':
    st=time.perf_counter()
    teacher()
    end=time.perf_counter()
    grouped()
    save([dict(profiling_s=end-st,cv_s=time.perf_counter()-end)],'offline')
