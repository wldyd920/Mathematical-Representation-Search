"""Verify all saved 13.1/13.2 point estimates without refitting a predictor."""
from tasks import np,pd,RES,save,DEVELOPMENT,NAMES,HERE,origin
from unknown import HIDDEN
from effects import PAIRS,EX,GROUPS,OPTIONS
from public_scores import references


def main():
    a=pd.read_csv(RES/'13/predictions.csv')
    t=pd.read_csv(RES/'13/tasks.csv')
    vals=pd.read_csv(RES/'12/outcomes.csv')
    mat=vals[vals.key<12].set_index(['dataset','seed','key'])
    ref=references()
    alg=pd.read_csv(HERE/'literature_operators.csv')
    raw=[]
    for row in a.itertuples():
        if row.section=='single':
            z=mat.loc[(row.dataset,row.split+1201,row.index)]
            raw.append(100*z.correct/z.n)
            assert row.index in HIDDEN[row.family]
        else:
            raw.append(100*ref['uv',alg.method[row.index]].loc[row.dataset,'0'])
            assert alg.group[row.index]==row.family
    np.testing.assert_allclose(raw,a.observed,atol=1.e-7)
    a['abs_err']=(a.observed-a.predicted).abs()
    keys=['section','dataset','family']
    point=a.groupby(keys).abs_err.mean()
    b=t[((t.section=='paper')&(t.model=='static'))|((t.section=='single')&(t.model=='joint'))].set_index(keys)
    np.testing.assert_allclose(point,b.loc[point.index,'mae'],atol=1.e-7)
    for task in t.section.unique():
        sub=t[t.section==task]
        assert sub.groupby('group').fold.nunique().max()==1
        assert sub.groupby(['model','dataset']).family.nunique().min()==4
        assert set(sub.dataset)<=set(DEVELOPMENT)
    for excl in HIDDEN.values():
        for i,pair in enumerate(PAIRS):
            if set(pair)&set(excl):
                continue
            idx=[j for j,k in enumerate(OPTIONS[i]) if k not in excl]
            assert len(idx)==7
            assert all(not set(GROUPS[k])&set(excl) for k in EX[i,idx])
    print(save([dict(raw_points=len(raw),published=(a.section=='paper').sum(),internal=(a.section=='single').sum(),
                     distinct_groups=t.group.nunique(),mae_gap=np.max(abs(point-b.loc[point.index,'mae'])))],'13/audit'))


if __name__=='__main__':
    main()
