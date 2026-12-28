"""Optional resumable transfer of large public archive files. Downloads only, no parsing."""
import sys
import time
from pathlib import Path
import requests
from archive20 import PANEL,sources
from shared import WORK

SEGMENT=16*1024*1024
DEST=WORK/'holdout'
DEST.mkdir(exist_ok=True)


def verified(f,meta):
    return (f.exists() and f.stat().st_size==meta['size'] and
            sources.hashes(f)[1]==meta['checksum'].split(':')[1])


def fetch(meta):
    name=meta['key']
    size=meta['size']
    final=DEST/name
    if final.exists():
        assert verified(final,meta)
        return
    cache=WORK/'segments'
    cache.mkdir(exist_ok=True)
    part=cache/name
    url=meta['download_url']
    with requests.Session() as session:
        for attempt in range(2):
            while not part.exists() or part.stat().st_size<size:
                if verified(final,meta):
                    return
                start=part.stat().st_size if part.exists() else 0
                last=min(size,start+SEGMENT)-1
                for q in range(6):
                    try:
                        with session.get(url,headers={'Range':f'bytes={start}-{last}',
                             'Accept-Encoding':'identity'},timeout=(30,170),stream=True) as r:
                            r.raise_for_status()
                            if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{last}/{size}':
                                raise ValueError('server did not acknowledge the range')
                            buf=r.content
                        if len(buf)!=last-start+1:
                            raise ValueError('incomplete segment')
                        with part.open('ab') as f:
                            assert f.tell()==start
                            f.write(buf)
                        print(name,last+1,size,flush=True)
                        break
                    except (ValueError,requests.RequestException) as exc:
                        if q==5:
                            raise
                        code=getattr(getattr(exc,'response',None),'status_code',None)
                        time.sleep(max(45 if code==429 else 3,2**q))
            if verified(part,meta):
                if not final.exists() and not final.with_suffix('.part').exists():
                    part.rename(final)
                print('checked',name,flush=True)
                return
            part.rename(part.with_suffix('.incomplete-'+str(time.time_ns())))
    raise ValueError('unexpected original archive checksum: '+name)


if __name__=='__main__':
    book=sources.catalogue()
    names=[d+'_'+s+'.ts' for d in PANEL for s in ['TRAIN','TEST']]
    for name in sys.argv[1:] or names:
        if name not in names:
            raise ValueError("not a fixed outer file")
        fetch(book[name])
