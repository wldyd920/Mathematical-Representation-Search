"""Post-score search in the 118 pinned literature tables. Not a leaderboard."""
import csv
import io
import re
import numpy as np
import pandas as pd
from survey18 import index,fetch,destination
from tasks import save
from score18 import rd
from lock18 import verify

TARGETS=['EigenWorms','TactileTextureRecognition','UCDHE-Rowing-MC']
NON_SCORES={'','Batch','Win_pct','Length','Train size per class','Avg Train'}
ALIASES={'eigenworms':'EigenWorms','eigenwormsew':'EigenWorms','ew':'EigenWorms',
         'eigenworm':'EigenWorms','tactiletexturerecognition':'TactileTextureRecognition',
         'ucdherowingmc':'UCDHE-Rowing-MC','ucdheclfmcrowing':'UCDHE-Rowing-MC'}


def norm(s):
    return re.sub('[^a-z0-9]','',s.lower())


def scan():
    verify()
    v=rd('leader_check').set_index('dataset')
    # Source selection for this extra search was made after looking at the primary outcomes.
    assert sorted(v[(v.pool=='sealed')&(v.expanded_gap>=-1.e-7)].index)==TARGETS
    sums=rd('survey_sha256')
    rows=[];found=[]
    for src,match in zip(index().itertuples(index=False),sums.to_dict('records'),strict=True):
        assert fetch(src)==match
        raw=destination(src).read_bytes().decode('utf-8-sig',errors='replace')
        table=list(csv.reader(io.StringIO(raw)))
        hits=0;cells=0
        for i,line in enumerate(table):
            if not line:
                continue
            d=ALIASES.get(norm(line[0]))
            if d is None:
                continue
            assert i>0 and len(line)==len(table[0])
            hits+=1
            z=[]
            for header,val in zip(table[0][1:],line[1:]):
                if header in NON_SCORES or val in {'','nan','NaN','N/A','-'}:
                    continue
                name=src.source if header=='0' else header
                z.append((name,val,float(val)))
            assert len(z)>0
            percent=max(val for _,_,val in z)>1.
            for method,entry,val in z:
                number=val if percent else 100*val
                assert np.isfinite(number) and 0<=number<=100
                rows.append(dict(category=src.category,source=src.source,blob=src.blob,row=i+1,
                       dataset=d,alias=line[0],method=method,value=entry,units='percent' if percent else 'fraction',
                       reported_pct=number,screen_over_mrs=bool(number>v.loc[d].mrs+1.e-7)))
            cells+=len(z)
        found.append(dict(category=src.category,source=src.source,blob=src.blob,rows=hits,numbers=cells))
    assert len(found)==118
    summary=save(found,'18/paper_matches')
    a=save(rows,'18/paper_screen','%.12g')
    # Inspect the original article before adding an entry as literature evidence.
    assert set(a[a.screen_over_mrs].method)=={'RFM'}
    w=v.loc['EigenWorms']
    assert w.train==128 and w.test==131
    observations=[dict(dataset='EigenWorms',method='RFM',article='Fauvel et al., XEM',
            reference='https://arxiv.org/pdf/2005.03645v5#page=22',protocol_page=16,table=7,
            same_archive_split='author statement, counts match',train=128,test=131,
            reported_pct=100.,mrs_pct=w.mrs,difference_pp=w.mrs-100.,
            input_hash_confirmed=False,locally_reproduced=False)]
    save(observations,'18/literature_check','%.14g')
    print(len(summary),'files;',int((summary.rows>0).sum()),'matching files;',len(a),'cells')
    print(a.nlargest(5,'reported_pct')[['dataset','source','method','reported_pct']].to_string(index=False))


if __name__=='__main__':
    scan()
