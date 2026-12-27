"""Audit task siblings and summarize the consequence of the stricter provenance rules."""
from tasks import CACHE,RES,pd,np,save,origin,DEVELOPMENT,POOLS,sys
from sources import hashes
from stats_mrs import contrast
from pathlib import Path
import io
import requests
import subprocess

SHA='5b7a587e9763467035e531e83c84e668aa40ac0b'
BASE='a3d1753'
URL='https://raw.githubusercontent.com/automl/ucr-provenance-audit/'+SHA+'/ucr_provenance_audit.csv'
DIGEST='0f528c8f4807ba77d5c23d8a04acfef4be984f14a7408b0bd97e2c11a5e0e2c7'


def old(name):
    from tasks import ROOT
    return pd.read_csv(io.BytesIO(subprocess.check_output(['git','show',BASE+':results/12-18/'+name+'.csv'],cwd=ROOT)))


def audit():
    p=CACHE/'provenance.csv'
    if not p.exists():
        r=requests.get(URL,timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    assert hashes(p)[0]==DIGEST
    z=pd.read_csv(p)
    cols=['dataset','sibling_family','split_verdict','n_train','n_test']
    z=z[cols].rename(columns={'dataset':'original'})
    d=pd.read_csv(RES/'datasets.csv')
    d['original']=d.dataset.str.replace('_nmv$|_eq$','',regex=True)
    d=d.merge(z,on='original',how='left',validate='m:1')
    d['original_group']=d.dataset.map(old('datasets').set_index('dataset').group)
    assert all(d.group==d.dataset.map(origin))
    assert (d.dropna(subset=['sibling_family']).groupby('sibling_family').group.nunique()==1).all()
    g=d[d.pool=='development'].group
    print('development',g.nunique(),'groups',len(g),'tasks')
    print('old and new',d[d.original_group!=d.group].groupby('group').dataset.apply(list).to_dict())
    save(d,'source_audit')
    return d


def changed(df):
    rows=[]
    plans=[
        ('12/paper_tasks','paper_near','paper sample, conditional',True),
        ('12/objectives_tasks','regret','joint contribution regression',True),
        ('12/nonlinear_tasks','regret','tree ranking',True),
        ('12/pilot_tasks','regret','small pilot',True),
        ('13/tasks','mae','paper unseen methods',True),
        ('13/tasks','mae','formula without pilot',True),
        ('13/tasks','mae','formula with pilot',True),
        ('13/decomposition','mae','task and formula additive',True)]
    filters=['dataset==dataset',"method=='all_flat'","method=='tree_rank'","model=='pilot_triple'",
             "section=='paper' and model=='static'","section=='single' and model=='joint'",
             "section=='single' and model=='pilot'","section=='single' and model=='additive'"]
    for (k,field,name,_),f in zip(plans,filters):
        row=dict(analysis=name,field=field)
        for version,z in [('initial',old(k)),('regrouped',pd.read_csv(RES/(k+'.csv')))]:
            block=z.query(f).groupby('group')[field].mean()
            row[version]=block.mean()
            row[version+'_groups']=len(block)
        rows.append(row)
    print(save(rows,'source_changes').round(4).to_string(index=False))


def sensitivity(tag,block,models,anchor):
    prov=pd.read_csv(RES/'source_audit.csv').set_index('dataset')
    flag=block.dataset.map(prov.split_verdict).fillna('unlisted')
    data=[]
    for name,mask in [('all',np.ones(len(flag),bool)),('omit_concern',flag!='Concern'),
                       ('omit_concern_and_related',~flag.isin(['Concern','Related periods'])),
                       ('unseen_source',block.disjoint.astype(bool)),('without_case_duplicates',block.overlap==0)]:
        for m in models:
            if m==anchor:
                continue
            use=block[mask].dropna(subset=[m,anchor])
            if len(use):
                data.append(dict(subset=name,**contrast(use,m,anchor)))
    return save(data,tag+'/sensitivity')


def probe():
    s=pd.read_csv(RES/'12/test_comparison.csv').query("pool=='probe'").copy()
    z=old('12/test_comparison').set_index('dataset').loc[s.dataset].reset_index()
    assert np.array_equal(z.dataset,s.dataset)
    models=['mrs12','corrected','fixed','legacy','pilot','full','stop','random']
    res=[]
    for k in models:
        ix=np.where(abs(s[k].values-z[k].values)>1.e-7)[0]
        sel=(s[k+'_pick'].values!=z[k+'_pick'].values)
        res.append(dict(model=k,initial=z[k].mean(),regrouped=s[k].mean(),
                        initial_speed=(z.full_s/z[k+'_s']).median(),regrouped_speed=(s.full_s/s[k+'_s']).median(),
                        different_pick=int(sel.sum()),different_accuracy=len(ix),
                        changed_tasks='|'.join(s.dataset.iloc[ix])))
    print(save(res,'12/regrouped_test').round(3).to_string(index=False))
    sensitivity('12',s,models,'fixed')
    # Report one-source deletion, including cases where the direction reverses.
    rows=[]
    for k in models:
        diff=(s[k]-s.fixed).groupby(s.group).mean()
        leave=(diff.sum()-diff)/(len(diff)-1)
        rows.append(dict(method=k,min_without=leave.min(),max_without=leave.max(),remove_for_min=leave.idxmin(),
                   remove_for_max=leave.idxmax(),most_influential=diff.abs().idxmax(),delta_in_group=diff.loc[diff.abs().idxmax()]))
    save(rows,'12/deletion')


if __name__=='__main__':
    df=audit()
    if 'internal' in sys.argv:
        changed(df)
    if 'test' in sys.argv:
        probe()
