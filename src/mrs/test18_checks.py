"""Confirm the separate recount and resource analysis on synthetic commitments only."""
from contextlib import ExitStack,redirect_stdout
import io
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
import score18 as sc
import support18 as sp
import performance18 as fc
import check18 as ck
from test18 import fixture


def run():
    labels,refs,records=fixture()
    def save(data,name,*args):
        frame=pd.DataFrame(data)
        records[name.split('/')[-1]]=frame
        return frame
    f=records['inputs']
    f['classes']=3
    f['seen_length']=60
    f['length']=60
    f['seen_channels']=f.channels
    records['commitments']['sequence']=np.arange(len(records['commitments']))
    d='demo23'
    records['batch_log']=pd.DataFrame([dict(dataset=d,step='done',role='stopped',
                            train=2400,test=30,agreement=np.nan,total_s=2.1)])
    records['batch_predictions']=pd.DataFrame(dict(dataset=d,case=range(30),mrh_batch=labels[d][0]))
    with ExitStack() as stack:
        for mod in [sc,sp,fc]:
            stack.enter_context(patch.object(mod,'save',save))
            stack.enter_context(patch.object(mod,'rd',records.get))
            stack.enter_context(patch.object(mod,'verify',lambda:True))
        stack.enter_context(patch.object(sp,'check_batch',lambda:True))
        for mod in [sc,sp]:
            stack.enter_context(patch.object(mod,'labels_for',labels.get))
        stack.enter_context(patch.object(sc,'references',lambda:refs))
        with redirect_stdout(io.StringIO()):
            q,t=sc.cases()
            sc.analyze(q,t)
            fc.calc()
            sp.sensitivity(sp.extra(q))
        assert len(records['search_cost'])==30
        m=records['memory_summary'].set_index('scope')
        assert m.loc['original','groups']==29 and m.loc['extended','groups']==30
        assert len(records['fixed_effects'])==10
        root=Path(stack.enter_context(TemporaryDirectory(prefix='mrs-test-')))
        for key in ['DATA','RESULT','OUT']:
            stack.enter_context(patch.object(ck,key,root))
        stack.enter_context(patch.object(ck,'checkfiles',lambda:True))
        for k,z in records.items():
            z.to_csv(root/(k+'.csv'),index=False)
        for pool,df in f.groupby('pool'):
            files=[]
            for row in df.itertuples():
                d=row.dataset
                for split,values in [('TRAIN',[0,1,2]),('TEST',labels[d][0])]:
                    payload=('@data\n'+''.join(f'2,3,4:{i}\n' for i in values)).encode('ascii')
                    name=f'{d}_{split}.ts'
                    (root/name).write_bytes(payload)
                    files.append(dict(file=name,sha256=hashlib.sha256(payload).hexdigest()))
            pd.DataFrame(files).to_csv(root/(pool+'_files.csv'),index=False)
        with redirect_stdout(io.StringIO()):
            data,cases,obs=ck.independent()
            ck.verify(data)
        assert cases==960 and obs==32*17-1
        changed=records['predictions'].reset_index(drop=True).copy()
        changed.loc[0,'mrs']=int(changed.loc[0,'mrs']+1)%3
        changed.to_csv(root/'predictions.csv',index=False)
        try:
            ck.independent()
        except AssertionError:
            pass
        else:
            raise AssertionError('Corrupted prediction escaped the recount')
    print('OK',cases,'synthetic cases',obs,'runs, missing reference, paired sensitivity, corruption detection')


if __name__=='__main__':
    run()
