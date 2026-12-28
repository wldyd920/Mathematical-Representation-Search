"""Inventory external results. Only compare Multiverse default resample, never missing -> zero."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import hashlib
import re
import sys
from archive20 import PANEL
from shared import WORK,OUT,MV,MV_URL,get_file,save,table,shafile,np,pd

RAW='https://raw.githubusercontent.com/'
OTHERS={
 'Masht':RAW+'joschac/masht/df5314b7d55dc7199e669c18be5f7e19b5496230/results/multiverse_results.csv',
 'TS-ICL_v2':RAW+'edf-lab/ts-icl/8eb749aaa587a61f4ab84634c1b73aef0d558844/bench/uea/reference/tsicl_v2_uea_30_resamples.csv',
}


def inventory():
    loc=get_file("multiverse.tree",f"https://api.github.com/repos/aeon-toolkit/multiverse/git/trees/{MV}?recursive=1")
    meta=json.loads(loc.read_text(encoding='utf8'))
    assert meta['sha']==MV and not meta['truncated']
    def wanted(row):
        s=row['path']
        return (s.startswith('published_results/') and s.endswith('.csv') or
                s.startswith('results/multiverse/') and s.endswith('_accuracy.csv') or
                s=='results/eeg/accuracy_mean.csv')
    items=[row for row in meta['tree'] if wanted(row)]
    assert sum(row['path'].startswith('results/multiverse/') for row in items)==32
    def grab(row):
        path=row['path']
        name=Path(path).parent.name
        table0=path.startswith('results/multiverse/')
        local='mv/'+name+'.csv' if table0 else 'refs25/'+path
        f=get_file(local,MV_URL+path,size=row['size'])
        payload=f.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\x00'+payload).hexdigest()==row['sha']
        return ('default' if table0 else 'literature',name,MV_URL+path,f)
    with ThreadPoolExecutor(3) as pool:
        all_files=list(pool.map(grab,items))
    for key,url in OTHERS.items():
        f=get_file('refs25/'+key+'.csv',url)
        all_files.append(('other',key,url,f))
    return all_files


def index():
    files=inventory()
    descriptors=[]
    for kind,name,url,f in files:
        # Search for explicit dataset names; underlying publications may use aliases.
        txt=f.read_bytes().decode('utf-8-sig',errors='replace')
        mentions=[d for d in PANEL if re.search(r'(?<!\w)'+re.escape(d)+r'(?!\w)',txt,flags=re.I)]
        descriptors.append(dict(source=kind,name=name,url=url,sha256=shafile(f),
                        bytes=f.stat().st_size,exact_name_hits='|'.join(mentions),hits=len(mentions)))
    df=save('25/reference_index',descriptors)
    print(df.groupby('source').hits.agg(['size','sum']))
    print(df.query("source!='default' and hits>0")[['name','exact_name_hits']].drop_duplicates())
    return files


def read_scores():
    rows=[]
    for kind,name,url,f in index():
        if kind!='default':
            continue
        with f.open(encoding='utf-8-sig',newline='') as h:
            reader=csv.reader(h)
            head=next(reader)
            idx=head.index('0')
            vals={}
            for row in reader:
                if not row or row[0] not in PANEL or len(row)<=idx:
                    continue
                if row[idx].strip().lower() in ('','nan','na','?'):
                    continue
                assert row[0] not in vals
                vals[row[0]]=float(row[idx])
        for d in PANEL:
            n=int(table('25/'+d+'/query').n.item())
            if d not in vals:
                rows.append(dict(dataset=d,method=name,resample=0,test_n=n,
                         accuracy=None,hits_if_exact=None,compatible=False,source=url))
                continue
            v=vals[d]
            assert 0<=v<=1
            exact=abs(v*n-round(v*n))<1.e-5
            rows.append(dict(dataset=d,method=name,resample=0,test_n=n,accuracy=100*v,
                         hits_if_exact=int(round(v*n)) if exact else None,compatible=exact,source=url))
    all_scores=save('25/reference_scores',rows)
    assert len(all_scores)==len(PANEL)*32 and not all_scores.duplicated(['dataset','method']).any()
    print('present scores with denominator discrepancy')
    print(all_scores[all_scores.accuracy.notna()&~all_scores.compatible].iloc[:,:6].to_string(index=False))
    return all_scores


def compare():
    baseline=read_scores()
    trial=table('25/metrics').pivot(index='dataset',columns='method',values='accuracy')
    reports=[]
    for d in PANEL:
        group=baseline[baseline.dataset==d]
        same=group[group.compatible]
        if len(same):
            best=same.accuracy.max()
            methods='|'.join(sorted(same.loc[same.accuracy>=best-1.e-9,'method']))
        else:
            best=np.nan
            methods=''
        s=trial.loc[d]
        reports.append(dict(dataset=d,primary=int(d==PANEL[0]),auxiliary=int(d==PANEL[-1]),
                     coverage=len(same),reported=group.accuracy.notna().sum(),best_method=methods,
                     best=best,D=s.D,delta_pp=s.D-best,relative_percent=100*(s.D/best-1) if best>0 else np.nan,
                     A=s.A,fixed=s.fixed,uniform=s.uniform,raw_boost=s.raw_boost,
                     D_search=s.D_search,D_vote=s.D_vote,uniform_search=s.uniform_search,
                     uniform_vote=s.uniform_vote))
    summary=save('25/comparison',reports)
    print(summary.iloc[:,:12].round(4).to_string(index=False))
    # Do not compute a pooled score over different method-specific task subsets.
    common=[]
    for method,t in baseline.groupby('method'):
        tasks=[d for d in PANEL[:-1] if len(t[(t.dataset==d)&t.compatible])]
        if tasks:
            scores=t.set_index('dataset').loc[tasks].accuracy.to_numpy()
            diff=trial.loc[tasks,'D'].to_numpy()-scores
            common.append(dict(method=method,n=len(tasks),datasets='|'.join(tasks),
                 reported=scores.mean(),D=trial.loc[tasks,'D'].mean(),delta_pp=diff.mean(),
                 wins=sum(diff>1.e-8),ties=sum(abs(diff)<=1.e-8),losses=sum(diff< -1.e-8)))
    save('25/head_to_head',common)


if __name__=='__main__':
    {'index':index,'compare':compare}[sys.argv[1]]()
