"""Identify paper results by exact data/method match, separate from measured programs.

These descriptions capture method families, not the exact graph of each reported run.
No scores are loaded for tasks outside the prior cohort in the learner.
"""
from shared import MV, MV_URL, get_file, shafile, save, table, np, pd
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Layer order follows the listed aeon reference implementations. Parameters
# from the papers are not silently substituted for the actual archive runs.
COARSE = {
    'MRHydra':('convolution_based/_mr_hydra','input>multirocket_scale+hydra_sparse_scale>concat>ridge_cv'),
    'ROCKET':('convolution_based/_rocket','input>random_convolution>max_ppv>scale>ridge_cv'),
    'Arsenal':('convolution_based/_arsenal','input>rocket_family>scale>ridge_cv>weighted_vote'),
    'QUANT':('interval_based/_quant','input>derivative_spectrum_intervals>quantiles>extra_trees'),
    'RDST':('shapelet_based/_rdst','input>dilated_shapelet>distance_position_frequency>scale>ridge_cv'),
    'Summary':('feature_based/_summary','input>channel_summary>random_forest'),
    'Catch22':('feature_based/_catch22','input>catch22>random_forest'),
    'FreshPRINCE':('feature_based/_fresh_prince','input>tsfresh>rotation_forest'),
    'HC2':('hybrid/_hivecote_v2','input>stc+arsenal+drcif+tde>weighted_vote'),
    'STSF':('interval_based/_stsf','input>diff_spectrum_intervals>stats>tree_vote')
}


def results(method):
    return MV_URL+'results/multiverse/'+method+'/'+method+'_accuracy.csv'


def read_method(name):
    path = get_file('mv/'+name+'.csv',results(name))
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f)
        header=next(reader)
        pos=header.index("0")
        vals={}
        for row in reader:
            if not row or len(row)<=pos or row[pos].strip().lower() in ('','nan','na','?'):
                continue
            assert row[0] not in vals
            vals[row[0]]=float(row[pos])
            assert 0<=vals[row[0]]<=1
    return path,vals


def paper(name):
    code,pipe=COARSE[name]
    path,vals=read_method(name)
    url='https://raw.githubusercontent.com/aeon-toolkit/aeon/v1.3.0/aeon/classification/'+code+'.py'
    src = get_file('mv/'+name+'.py',url)
    return dict(method=name,coarse_pipeline=pipe,source=results(name),sha256=shafile(path),
                reference=url,reference_hash=shafile(src),fit_settings='unknown',exact_graph=0), vals


def collect():
    df=table('20/sources')
    items,records=[],[]
    with ThreadPoolExecutor(3) as workers:
        for item,v in workers.map(paper,COARSE):
            items.append(item)
            for row in df.itertuples():
                if row.split!='prior' or row.dataset not in v:
                    continue
                records.append(dict(dataset=row.dataset,source=row.source,method=item['method'],
                                    split='prior',resample=0,accuracy=v[row.dataset]))
    save('20/pipelines',items)
    data=save('20/auxiliary',records)
    assert not data.duplicated(['dataset','method']).any()
    print('auxiliary',len(data),data.dataset.nunique(),data.source.nunique(),data.method.nunique())


if __name__=="__main__":
    collect()
