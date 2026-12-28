"""Secondary decomposition and multiplicity sensitivity. Uses no new observations."""
from shared import np,pd,table,save
from inference import contrast


def run():
    a=table('24/all_candidates').query("arm=='D'").groupby('dataset').mean(numeric_only=True)
    b=table('24/crossed').groupby(['dataset','arm']).mean(numeric_only=True)
    pick=b['mean'].unstack()
    d=b.xs('D',level='arm')
    assert len(a)==len(d)==20 and a.index.equals(d.index)
    x=pd.DataFrame(dict(best=a.oracle,offered=d.upper,selected=d['mean'],
            proposal_loss=a.oracle-d.upper,decision_loss=d.miss,fixed=a.fixed,
            global_choice=a.selected,uniform=pick.UD,updated=pick.D,initial=pick.A,
            proposal_gain_initial=pick.A-pick.UA,proposal_gain_updated=pick.D-pick.UD,
            picked_vs_random=pick.D-a.random))
    assert np.allclose(x.best-x.selected,x.proposal_loss+x.decision_loss)
    save('24/gap_by_source',x.reset_index())
    rows=[]
    for left,right in [('best','offered'),('offered','selected'),('best','selected'),
                       ('decision_loss','proposal_loss'),('global_choice','selected'),
                       ('selected','fixed'),('global_choice','fixed'),('updated','initial'),
                       ('proposal_gain_updated','proposal_gain_initial'),('picked_vs_random',None)]:
        rows.append(dict(left=left,right=right or 'zero',**contrast(x[left],x[right] if right else np.zeros(len(x)))))
    stats=save('24/gap_summary',rows)
    p=table('24/cross_tests')
    p=p.sort_values('sign_p',kind='stable').reset_index(drop=True)
    p['holm_sign_p']=np.minimum(1.,np.maximum.accumulate(p.sign_p.to_numpy()*np.arange(len(p),0,-1)))
    save('24/sign_sensitivity',p[['metric','left','right','sign_p','holm_sign_p']])
    print('sign family',len(p),'surviving',int((p.holm_sign_p<.05).sum()))
    print('relative share',x.decision_loss.sum()/(x.decision_loss+x.proposal_loss).sum())
    print(stats[['left','right','mean','lo','hi','wins','ties','losses']].round(4).to_string(index=False))


if __name__=='__main__':
    run()
