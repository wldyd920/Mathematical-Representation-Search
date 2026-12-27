"""Record an explicit secondary resource stop and let unrelated controls continue.

This wraps the immutable original worker. It never attempts a different setting.
"""
import ast
import json
import sys
from pathlib import Path
from measure18 import ALL,file,go,result_file,load,LIMIT

REASONS=('9GiB-worker','8GiB-system-reserve')


def record(reason):
    if not isinstance(reason,dict):
        raise ValueError('Not a memory stop')
    d=reason['dataset']
    if d not in ALL or reason.get('reason') not in REASONS:
        raise ValueError('Unexpected task or reason for stop')
    assert reason['arm']=='reference' and reason['limited'] is True
    assert float(reason['peak_mib'])>0
    parent=json.loads(file(d,'stop-reference.json').read_text())
    assert parent['dataset']==d and parent['limited'] is False
    data=load(file(d,'input-reference.npz'))[0]['input']
    assert data['train']>LIMIT and not result_file(d,'mrh',0,True).exists()
    dest=file(d,'stop-limited.json')
    if dest.exists():
        assert json.loads(dest.read_text())==reason
    else:
        dest.write_text(json.dumps(reason,allow_nan=False))
    print('secondary resource stop',d,reason['peak_mib'],flush=True)


def restore(path):
    data=Path(path).read_bytes()
    lines=data.decode('utf-16' if data.startswith(b'\xff\xfe') else 'utf-8-sig').splitlines()
    entry=[l for l in lines if l.startswith('RuntimeError: {')]
    assert len(entry)==1
    reason=ast.literal_eval(entry[0].removeprefix('RuntimeError: '))
    record(reason)


def remaining():
    for i,d in enumerate(ALL):
        failure=file(d,'stop-limited.json')
        if failure.exists():
            record(json.loads(failure.read_text()))
            continue
        if file(d,'stop-reference.json').exists():
            meta=load(file(d,'input-reference.npz'))[0]['input']
            if meta['train']<=LIMIT or result_file(d,'mrh',0,True).exists():
                continue
        if result_file(d,'mrh',2).exists():
            continue
        try:
            go('reference',[i])
        except RuntimeError as exc:
            if len(exc.args)!=1 or not isinstance(exc.args[0],dict) or not exc.args[0].get('limited'):
                raise
            record(exc.args[0])


if __name__=='__main__':
    if len(sys.argv)==1:
        remaining()
    else:
        restore(sys.argv[1])
