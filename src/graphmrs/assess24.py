"""Join a sealed recommendation log to actual validation results, then do paired contrasts."""
import time
from shared import save,table,WORK,OUT,digest,np,pd,seedof
from run24 import audit
from feedback import ARMS,MARKS,SEEDS
from execute import TrialBank,warm
from data22 import stage_split
from programs import Program
from threadpoolctl import threadpool_limits
from inference import contrast
import sys


def fit():
    audit()
    warm()
    choices=table("24/choices")
    results=[]
    for d,df in choices.groupby('dataset'):
        x,y,q,t,split=stage_split(d)
        bank=TrialBank(x,y,q)
        for code in sorted(df.program.unique(),key=seedof):
            p=Program.read(code)
            yhat,log=bank.fit_one(p)
            results.append(dict(**split,program=code,hits=(yhat==t).sum(),
                               pred_hash=digest(yhat.astype('<i8').tobytes()),**log))
        print(d,len(df.program.unique()),len(results),flush=True)
    save("24/fits",results)


def summarize():
    c=table("24/choices")
    f=table("24/fits")
    z=c.merge(f[['dataset','program','hits','val_n','fit','feature_bytes']],
              on=['dataset','program'],how='inner',validate='many_to_one')
    assert len(z)==len(c)
    z['accuracy']=100*z.hits/z.val_n
    z['mae']=abs(z.accuracy-100*z.estimated)
    z['time_error']=np.exp(abs(np.log(z.fit/z.seconds)))
    z['size_error']=np.exp(abs(np.log(z.feature_bytes_x/z.feature_bytes_y)))
    orig=c.query("arm=='A' and experience==0").set_index(['seed','dataset']).program
    z['changed']=[int(prog!=orig.loc[(seed,d)]) for prog,seed,d in zip(z.program,z.seed,z.dataset)]
    ag=z.groupby(['dataset','arm','experience'])[['accuracy','mae','fit','time_error','size_error',
                            'changed','entropy','novel']].mean().reset_index()
    save('24/by_task',ag)
    sd=z.groupby(['seed','arm','experience']).accuracy.mean().reset_index()
    save('24/by_order',sd)
    curves=ag.groupby(['arm','experience']).agg(accuracy=('accuracy','mean'),
        mae=('mae','mean'),changed=('changed','mean'),entropy=('entropy','mean'),
        novel=('novel','mean'),fit=('fit','median'),time_error=('time_error','median'),
        size_error=('size_error','median')).reset_index()
    s=table('24/state').groupby(['arm','experience'])[['initial_mae','initial_selected']].mean().reset_index()
    curves=curves.merge(s,on=['arm','experience'])
    save('24/curves',curves)
    print(curves[curves.experience==18].round(4).to_string(index=False))
    cs=[]
    for step in MARKS[1:]:
        t=ag[ag.experience==step].pivot(index='dataset',columns='arm',values='accuracy')
        for a,b in ['DA','BA','CA','DB','DC','DF','DG','DH','ED','EA','FA','GA','HA']:
            cs.append(dict(experience=step,effect=f'{a}-{b}',**contrast(t[a],t[b])))
        cs.append(dict(experience=step,effect='D-B-C+A',**contrast(t.D-t.B,t.C-t.A)))
    comp=save('24/contrasts',cs)
    print(comp[(comp.experience==18)&(comp.effect.isin(['D-A','B-A','C-A','D-B-C+A','D-F']))].round(4).to_string(index=False))
    feed=table('24/feedback')
    episodes=table('24/episodes')
    clocks=feed.groupby(['seed','arm']).agg(evaluations=('n','size'),
                               fit_seconds=('fit','sum'),mean_bytes=('feature_bytes','mean')).reset_index()
    save('24/budgets',clocks)
    assert clocks.evaluations.eq(90).all()
    print('feedback',len(feed),'real',sum(feed.reused==0),'sec',episodes.wall.sum(),
          'transfer',len(c),'real',len(f))
    # Match by the proposal slot before sampling a held-out score. These are diagnostics.
    st=c[c.experience==18].pivot(index=['dataset','seed'],columns='arm',values='program')
    print('program changed D vs A',int(sum(st.D!=st.A)),'of',len(st))


if __name__=='__main__':
    with threadpool_limits(1):
        if 'fit' in sys.argv:
            fit()
        summarize()
