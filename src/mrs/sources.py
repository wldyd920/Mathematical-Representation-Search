"""Fetch versioned TSML files. No data or credentials enter git."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
import sys
import tempfile
import time

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = Path(os.environ.get('MRS_DATA', Path(tempfile.gettempdir())/'mrs-12-18'))
CACHE.mkdir(exist_ok=True, parents=True)
RES = ROOT/'results/12-18'
RES.mkdir(exist_ok=True, parents=True)
POOLS = json.loads((HERE/'cohorts.json').read_text())
SHA = 'bf70850fffa51f47f77ccd8755cfb83107a74c85'
URL = 'https://raw.githubusercontent.com/time-series-machine-learning/tsml-repo/'+SHA+'/manifest/zenodo_files.jsonl'
MANIFEST = '31db03aabfd1508e191c2ad2a7726da51b8e20e2ec3974b1a3331c3b2d9eed3e'


def hashes(path):
    s, m = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            s.update(b)
            m.update(b)
    return s.hexdigest(), m.hexdigest()


def catalogue():
    p = CACHE/'zenodo-files.jsonl'
    if not p.exists():
        r = requests.get(URL, timeout=75)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest() == MANIFEST
        p.write_bytes(r.content)
    assert hashes(p)[0] == MANIFEST
    best = {}
    for row in map(json.loads, p.read_text().splitlines()):
        key = row['key']
        if key not in best or row['record_id'] > best[key]['record_id']:
            best[key] = row
    return best


def fetch(meta):
    key, idx = meta['key'], meta['record_id']
    assert Path(key).name == key
    path = CACHE/key
    md5 = meta['checksum'].split(':')[1]
    for k in range(6):
        tmp = path.with_suffix('.part')
        try:
            if not path.exists():
                url = (f'https://zenodo.org/records/{idx}/files/{key}?download=1',
                       meta['download_url'], f'https://zenodo.org/records/{idx}/files/{key}')[k % 3]
                with requests.get(url, timeout=(25, 125), stream=True) as response:
                    response.raise_for_status()
                    with tmp.open('wb') as out:
                        for chunk in response.iter_content(256*1024):
                            out.write(chunk)
                if tmp.stat().st_size != meta['size'] or hashes(tmp)[1] != md5:
                    raise ValueError('manifest integrity check')
                tmp.replace(path)
            sha, actual = hashes(path)
            if md5 != actual:
                raise RuntimeError('file changed '+str(path))
            print('checked', key, path.stat().st_size, flush=True)
            return dict(file=key, record=idx, bytes=meta['size'], sha256=sha, md5=md5)
        except (requests.RequestException, ValueError) as exc:
            print('retry', k+1, key, str(exc)[:90], flush=True)
            if k == 5:
                return None
            code = getattr(getattr(exc, 'response', None), 'status_code', None)
            pause = 45 if code == 429 else 4
            time.sleep(pause*(k+1))


def prepare(pool):
    ref = catalogue()
    todo = [ref[d+'_'+part+'.ts'] for d in POOLS[pool]
            for part in (['TRAIN'] if pool in ('extra','reserve') else ['TRAIN', 'TEST'])]
    assert not any(set(POOLS[pool]) & set(v) for k, v in POOLS.items() if k != pool)
    with ThreadPoolExecutor(max_workers=3) as e:
        rows = list(e.map(fetch, todo))
    if not all(rows):
        raise RuntimeError([a['key'] for a,b in zip(todo,rows) if b is None])
    out = RES/(pool+'_files.csv')
    if out.exists():
        with out.open() as f:
            assert list(csv.DictReader(f)) == [{k:str(v) for k,v in row.items()} for row in rows]
    else:
        with out.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    for pool in sys.argv[1:]:
        prepare(pool)
