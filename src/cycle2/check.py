"""Offline checks on the published snapshots. No test downloads or training."""
from bank import OUT,ROOT,W,BASE,np,pd
from predict import ci,paper
from search import audit
import re
def read(name):
    return pd.read_csv(OUT/(name+'.csv'),dtype={'paper':str,'id':str})
def same(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-6)
def verify():
    audit()
    s=read('screen')
    assert s.id.is_unique and (s.status=='text').sum()==200 and len(s)==202
    assert len(read('index'))==5865 and len(read('shortlist'))==500
    assert set(s.id)<=set(read('shortlist').id)<=set(read('index').id)
    for row in read('papers').itertuples():
        assert s.set_index('id').loc[row.paper,'sha256']==row.sha256
    eff=read('effects')
    assert len(eff)==708 and len(eff[eff.delta_pp<0])==485
    assert not eff.duplicated(['paper','table','dataset','setting','before','after']).any()
    assert paper().shape==(34,15) and paper().notna().all().all()
    tr=read('trials')
    assert tr.correct.between(0,tr.n).all()
    tr['val']=100*tr.correct/tr.n
    y=tr.pivot(index='dataset',columns='mask',values='val')
    assert y.shape==(48,1023) and y.notna().all().all()
    m=read('profiles').set_index('dataset')
    assert m.group.nunique()==45 and (m.unique_grams==10).all()
    assert (tr.n==tr.dataset.map(m.valid)).all()
    assert read('regrets').groupby('group').fold.nunique().max()==1
    for row in read('predictions').itertuples():
        cols=[int(i) for i in row.picks.split()]
        assert len(set(cols))==2 and set(cols)<=set(BASE)
        same(y.loc[row.dataset,BASE].max()-y.loc[row.dataset,cols].max(),row.gap)
    for row in read('selection').itertuples():
        d=read('regrets')
        if row.scope!='all':d=d[d.n>=10]
        v=d.groupby('group').mean(numeric_only=True)
        same(v[row.method].mean(),row.gap)
        same(ci(v.A-v[row.method]),[row.low,row.high])
    for r in read('search').itertuples():
        same(r.press,y.loc[r.dataset,r.press_mask])
        same(r.best,y.loc[r.dataset].max())
    for r in read('structure').itertuples():
        same(r.local,y.loc[r.dataset,r.local_mask])
        assert r.local_n<=48 and r.prior_n<=48
    f=read('forecast')
    assert len(f)==720
    for row in read('forecast_errors').itertuples():
        block=f[f.dataset==row.dataset]
        same(abs(block.actual-block[row.method]).mean(),row.mae)
    assert len(read('transfer'))==7
    z=read('independent')
    assert len(z)==12 and z.dataset.is_unique
    assert not set(z.dataset)&(set(y.index)|set(paper().index)|set(read('transfer').dataset))
    assert len(read('held_files'))==2*len(z)
    for r in read('independent_summary').itertuples():
        diff=z.MRS-z[r.method]
        same(r.accuracy,z[r.method].mean())
        same(r.mrs_gain,diff.mean())
        same(r.clean_gain,diff[z.overlap==0].mean())
        same([r.low,r.high],ci(diff))
        assert (r.wins,r.ties,r.losses)==((diff>1e-6).sum(),(abs(diff)<=1e-6).sum(),(diff< -1e-6).sum())
    from multi import check,IDS
    check()
    multi=read('multi_compare')
    assert set(multi.dataset)==set(IDS) and len(multi)==12
    assert len(read('uea_files'))==24 and not set(multi.dataset)&set(z.dataset)
    for r in read('multi_summary').itertuples():
        delta=multi.MRS-multi[r.method]
        same(r.accuracy,multi[r.method].mean())
        same(delta.mean(),r.mrs_gain)
        same(ci(delta),[r.low,r.high])
        assert (r.wins,r.ties,r.losses)==((delta>1e-6).sum(),(abs(delta)<=1e-6).sum(),(delta< -1e-6).sum())
    for p in [ROOT/'README.md',ROOT/'research/README.md',ROOT/'src/README.md',*ROOT.glob('*/cycle2/*.md')]:
        for path in re.findall(r'\]\(([^ )#]+)',p.read_text(encoding='utf8')):
            if '://' not in path:assert (p.parent/path).exists(),(p,path)
    print('PASS: provenance, grouped estimates, selections, held-out results, local links')
if __name__=='__main__':verify()
