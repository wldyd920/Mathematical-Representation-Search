"""Ablate the legacy batch dimension in both fitting and inference."""
from tasks import np, pd, ROOT, RES, CACHE, save, inputs, labels, origin, raw, NAMES
from learn import archive, design, forest
from library import sketch, summary_proxies
from evaluate_prior import EXCLUDE, reduce_training, metric
from shortlist import Prior
from stats_mrs import contrast


def test_layout():
    rng = np.random.default_rng(1199)
    x = rng.normal(size=(37,4,32))
    j = rng.permutation(len(x))
    for new in [False,True]:
        a,b = (summary_proxies(t,case_aligned=new) for t in (x,x[j]))
        diff = [i for i,K in enumerate(a)
                if not np.allclose(K.reshape(len(x),-1)[j],b[i].reshape(len(x),-1))]
        assert diff == ([] if new else [7])


def table():
    base = pd.read_csv(inputs.OUT/'history.csv')
    out = base.copy()
    fields = list(base.filter(regex='^x[0-9]+$'))
    for d,load in archive():
        x,y = load()
        y = labels(y)
        if x.ndim == 2:
            x = x[:,None,:]
        ix = base.dataset==d
        assert tuple(base.loc[ix,'op'])==NAMES
        a = sketch(x,y)
        b = sketch(x,y,case_aligned=True)
        np.testing.assert_allclose(a,design(base.loc[ix]),atol=1.e-7,rtol=1.e-7)
        out.loc[ix,fields] = b
    # Use the same serialization precision for both teacher tables.
    return save(out,'12/aligned_history','%.12g')


class Aligned(Prior):
    def __init__(self,train):
        self.model=forest().fit(design(train),train.quality)
        self.sources=sorted(train.dataset.unique())
        self.fixed=train.groupby('op').quality.mean().reindex(NAMES).to_numpy()

    def rank(self,x,y,rule='prediction'):
        if rule!='prediction':
            return super().rank(x,y,rule)
        p = self.model.predict(sketch(x,y,case_aligned=True))
        order = np.argsort(-p,kind='stable')
        return [NAMES[i] for i in order],p[order]


def evaluate():
    test_layout()
    h = RES/'12/aligned_history.csv'
    if not h.exists():
        table()
    hist = pd.read_csv(h)
    rows = []
    for tag,ds,exc,source in [('11K',inputs.TASKS,EXCLUDE,'sources'),
                             ('11L',inputs.L,EXCLUDE+list(inputs.L)+['FaceFour','Worms'],'l_sources')]:
        old = Prior(exc)
        new = Aligned(hist[hist.dataset.isin(old.sources)])
        assert old.sources==new.sources
        ref = pd.read_csv(inputs.OUT/('comparison.csv' if tag=='11K' else 'l_comparison.csv')).set_index('dataset')
        for d in ds:
            file = CACHE/f'layout-{tag}-{d}.json'
            if file.exists():
                import json
                rows.append(json.loads(file.read_text()))
                continue
            x,y,_ = raw(d,'TRAIN',source)
            v,t,_ = raw(d,'TEST',source)
            x,y = reduce_training(x,y)
            truth = np.searchsorted(np.unique(y),t)
            Y = labels(y)
            r = dict(dataset=d,series=tag,group=origin(d),test=len(t),fixed=ref.loc[d,'fixed'])
            for name,method in [('old',old),('aligned',new)]:
                s,info,_,_ = method.score(x,Y,v,3)
                r[name] = metric(s,truth)
                r[name+'_s'] = info['core_s']
                r[name+'_selected'] = info['chosen']
                r[name+'_correct'] = int((s.argmax(1)==truth).sum())
            np.testing.assert_allclose(r['old'],ref.loc[d,'prediction'],atol=1.e-6)
            assert r['old_selected']==ref.loc[d,'chosen' if tag=='11K' else 'prediction_chosen']
            r['changed'] = set(r['old_selected'].split('|'))!=set(r['aligned_selected'].split('|'))
            if not r['changed']:
                assert r['old_correct']==r['aligned_correct']
            print(tag,d,r['changed'],round(r['aligned']-r['old'],3),flush=True)
            rows.append(r)
            import json
            file.write_text(json.dumps(r))
    for r in rows:
        r['group']=origin(r['dataset'])
    df = save(rows,'12/layout_check')
    tests = []
    for tag,block in df.groupby('series'):
        for method in ('old','fixed'):
            tests.append(dict(series=tag,**contrast(block,'aligned',method)))
        print(tag,block.changed.sum(),block[['old','aligned','fixed']].mean().to_dict())
    print(save(tests,'12/layout_contrasts')[['series','right','group_mean','low','high']])


if __name__=='__main__':
    evaluate()
