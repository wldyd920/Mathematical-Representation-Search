"""Export exactly the precommitted first order at 18 tasks, without reading transfer labels."""
from shared import HERE,WORK,table,shafile
from feedback import state_digest,restore
from pathlib import Path
import re


def export():
    data=table('24/state')
    code=HERE/'mrs25.py'
    content=code.read_text(encoding='utf8')
    for arm in ['A','D']:
        row=data[(data.arm==arm)&(data.seed==2401)&(data.experience==18)]
        assert len(row)==1
        path=WORK/'runs24-v2'/f'{arm}_2401_18.npz'
        sha=shafile(path)
        a,b=restore(path)
        assert sha==row.archive.item()
        assert state_digest(a)==row.predictor.item() and state_digest(b)==row.generator.item()
        content,n=re.subn('"'+arm+'":"[0-9a-f]{64}"','"'+arm+'":"'+sha+'"',content)
        assert n==1
        (HERE/(arm+'.npz')).write_bytes(path.read_bytes())
        print(arm,sha)
    code.write_text(content,encoding='utf8',newline='\n')


if __name__=='__main__':
    export()
