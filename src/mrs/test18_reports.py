"""Exercise all report generators on artificial values before inspecting held-out outcomes."""
import io
from contextlib import redirect_stdout,ExitStack
from unittest.mock import patch
import numpy as np
import pandas as pd
import score18 as score
import supplement18 as verify
import records18 as markdown
import repeat_scores18 as repeats
from test18 import fixture


def check_board():
    labels,refs,cache=fixture()
    def store(data,key,*args):
        t=pd.DataFrame(data)
        cache[key.split('/')[-1]]=t
        return t
    with ExitStack() as ctx:
        for mod in [score,verify]:
            ctx.enter_context(patch.object(mod,'rd',cache.get))
            ctx.enter_context(patch.object(mod,'save',store))
        ctx.enter_context(patch.object(score,'verify',lambda:True))
        ctx.enter_context(patch.object(score,'references',lambda:refs))
        ctx.enter_context(patch.object(score,'labels_for',labels.get))
        q,t=score.cases()
        a=pd.DataFrame([dict(dataset='demo01',matched='demo01',method='another',
                     accuracy=60.,condition='supplemental')])
        cache['other_scores']=a
        verify.summary(a.rename(columns={'matched':'source'}))
        page=markdown.tables(cache['leader_check'],q.set_index('dataset'),
                     {'median':2.3},{d:500+i for i,d in enumerate(labels)})
    assert page.count('https://zenodo.org/records/')==32
    assert '60.00%' in page and '2.30배' in page and '| nan' not in page
    assert page.count('| demo')==30
    return page


def check_repeats():
    which=repeats.UCR+repeats.UEA
    names=[repeats.local(d) for d in which]
    q=pd.DataFrame(dict(group=which,test=10),index=which)
    raw=pd.DataFrame(np.ones((len(which),30))*.7,index=names,columns=[str(i) for i in range(30)])
    refs={('uv',k):raw for k in ['TIGER','KG-MTP','old']}
    additional=pd.DataFrame([dict(dataset=name,resample=k,auto=.4,auto_cov=.6)
                               for name in names for k in range(30)])
    cache={'split_summary':pd.DataFrame(dict(dataset=which,ts_icl='shape',python_set=29,java_set=0)),
           'version_check':pd.DataFrame(dict(dataset=which,verified_metadata=True))}
    results=[]
    for d in which:
        for k in range(30):
            results.append(dict(dataset=d,protocol='tiger' if d in repeats.UCR else 'python',
                            resample=k,group=d,mrs=80. if k else 70.,absolute=3.,recipe='R'))
    results=pd.DataFrame(results)
    def store(data,key,*args):
        t=pd.DataFrame(data)
        cache[key.split('/')[-1]]=t
        return t
    with ExitStack() as ctx:
        for name,fn in [('save',store),('ts_table',lambda multi:additional),('rd',cache.get),('references',lambda:refs)]:
            ctx.enter_context(patch.object(repeats,name,fn))
        repeats.aggregate(q,results)
    primary=cache['repeats'].query('primary')
    assert len(primary)==420
    s=cache['repeat_means'].query('primary')
    np.testing.assert_allclose(s[s.kind=='UCR'].delta,290/30)
    np.testing.assert_allclose(s[s.kind=='UEA'].delta,590/30)
    assert not repeats.read_count([.71]*30,10,1.e-7)[1]


if __name__=='__main__':
    with redirect_stdout(io.StringIO()):
        check_board()
        check_repeats()
    print('OK 32 synthetic table entries, 420 main split pairs, integer checks and secondary comparisons')
