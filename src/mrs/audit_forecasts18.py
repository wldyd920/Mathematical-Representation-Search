"""Check post-score forecast summaries by explicit pair enumeration, not matrix products."""
import itertools
from statistics import fmean
from lock18 import verify
from score18 import rd


def equal(a,b):
    assert abs(a-b)<1.e-6,(a,b)


def check():
    verify()
    led=rd('test_comparison').query('pool=="sealed"').set_index('dataset')
    guesses=rd('estimates')
    formulas=list(guesses.recipe.drop_duplicates())
    assert len(formulas)==8
    allowed=rd('alignment').set_index(['method','metric'])
    summary=rd('error_summary').set_index('method')
    choices=rd('decision_effects').set_index('dataset')
    methods=sorted(summary.index)
    assert len(methods)==7
    raw={d:guesses[guesses.dataset==d].set_index('recipe') for d in led.index}
    for method in methods:
        p={d:table[method].to_dict() for d,table in raw.items()}
        selected={d:max(formulas,key=scores.__getitem__) for d,scores in p.items()}
        for key in ['rank','rank_halfpp','rank_two','choice']:
            scores=allowed.loc[(method,key)]
            same=[];other=[];eligible=[]
            for d,row in led.iterrows():
                n=row.test
                hits={k:row[k+'_correct'] for k in formulas}
                comparisons=[]
                for i,j in itertools.combinations(formulas,2):
                    if hits[i]==hits[j]:
                        continue
                    l,r=(i,j) if hits[i]>hits[j] else (j,i)
                    if key=='rank_halfpp' and (hits[l]-hits[r])*100/n<.5:
                        continue
                    if key=='rank_two' and hits[l]-hits[r]<2:
                        continue
                    comparisons.append((l,r))
                if key=='choice' or comparisons:
                    eligible.append(d)
            for d in eligible:
                row=led.loc[d]
                n=row.test
                hits={k:row[k+'_correct'] for k in formulas}
                def score(c):
                    if key=='choice':
                        return 100*hits[selected[c]]/n
                    values=[]
                    for a,b in itertools.combinations(formulas,2):
                        gap=hits[a]-hits[b]
                        if gap==0 or (key=='rank_halfpp' and abs(gap/n)<.005) or (key=='rank_two' and abs(gap)<2):
                            continue
                        change=p[c][a]-p[c][b]
                        values.append(50 if abs(change)<1.e-9 else 100 if gap*change>0 else 0)
                    return fmean(values)
                same.append(score(d))
                other.append(fmean(score(c) for c in eligible))
            assert scores.n==len(same)
            equal(fmean(same),scores.observed)
            equal(fmean(other),scores.random_pair_mean)
            equal(fmean(same)-fmean(other),scores.alignment)
        level=[];relative=[];absolute=[]
        for d,row in led.iterrows():
            errs=[p[d][k]-row[k+'_correct']*100/row.test for k in formulas]
            center=fmean(errs)
            level.append(center**2)
            relative.append(fmean((x-center)**2 for x in errs))
            absolute.append(fmean(abs(x) for x in errs))
            if method=='pilot':
                v=choices.loc[d]
                assert v.pick==selected[d]==row.mrs_pick
                equal(v.predicted_margin,p[d][v.pick]-p[d]['wide_radial_C'])
                equal(v.actual_margin,(row.mrs_correct-row.wide_radial_C_correct)*100/row.test)
                assert v.at_ceiling==len([s for s in p[d].values() if s==100])
        row=summary.loc[method]
        equal(row.task_level_mse,fmean(level))
        equal(row.relative_mse,fmean(relative))
        equal(row.mae,fmean(absolute))
        equal(row.mse,fmean(level)+fmean(relative))
    s=rd('decision_summary').set_index('scope')
    assert s.loc['ceiling_tie','hits']==choices.loc[choices.at_ceiling>=2,'hit_diff'].sum()
    equal(sum(s.loc[k,'contribution'] for k in ['ceiling_tie','lowest_delta','without_both']),
          s.loc['all','actual'])
    assert sum(s.loc[k,'n'] for k in ['ceiling_tie','lowest_delta','without_both'])==len(led)
    print('Recomputed 7 forecasts x 4 pair/selection scores, squared terms and decisions.')


if __name__=='__main__':
    check()
