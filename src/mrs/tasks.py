"""Dataset boundary. Evaluation labels are never returned by the prediction loader."""
from sources import HERE, ROOT, CACHE, RES, POOLS, hashes
from pathlib import Path
import itertools
import sys
import hashlib
import time
import functools
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT/'src/prior'))
import inputs
from learn import archive, family
from evaluate_prior import raw
from library import NAMES, sample
from operators import labels

FIXED = ('motif', 'blocks', 'wavelet')
DEVELOPMENT = [*pd.read_csv(inputs.OUT/'history.csv').dataset.unique(),
               *(d for d in inputs.TASKS if d!='Fungi'), *inputs.L, *POOLS['extra'], *POOLS['reserve']]
OTHER = {d:p for p in ['probe','sealed','paper','oracle'] for d in POOLS[p]}
assert len(DEVELOPMENT) == len(set(DEVELOPMENT)) == 150
assert not set(DEVELOPMENT) & OTHER.keys()


def origin(d):
    # Conservative groupings; group is not a claim of subject identity.
    # Additional source relationships verified against UCR provenance audit 5b7a587.
    if d in ('Chinatown','MelbournePedestrian_nmv','MelbournePedestrian'):
        return 'melbourne'
    if d in ('BME','UMD'):
        return 'bell-generator'
    if d in ('Car','Plane'):
        return 'thakoor-silhouettes'
    if d in ('BeetleFly','BirdChicken'):
        return 'shapes'
    for alias, bits in {
        'hand-bones': ('Phalan','HandOutlines','BoneIntensities','BoneProb'),
        'kitchen': ('Kitchen','ScreenType','Refrigeration','ElectricDevices','ElectricDeviceDetection','Computers'),
        'gesture-video': ('GestureMidAir','GesturePebble'),
        'wiimote': ('Wiimote',),
        'fetal': ('NonInvasiveFetal',),
        'shapes': ('MixedShapes','ShapesAll'),
        'heartbeat': ('PhoneHeartbeat','Heartbeat'),
        'words': ('FiftyWords','WordSynonyms'),
        'ECG': ('ECG200','ECG5000','TwoLeadECG','ECGFiveDays'),
        'faces': ('FacesUCR','FaceFour','FaceAll'),
        'EOG': ('EOG',),
        'worms': ('Worms','EigenWorms'),
        'KERAAL': ('KERAAL',),
        'Flood': ('FloodModeling',),
        'Dodger': ('DodgerLoop',),
        'Aconity': ('Aconity',),
        'Ethanol': ('Ethanol',),
        'UCDHE': ('UCDHE',),
        'WISDM': ('WISDM',),
    }.items():
        if any(a in d for a in bits):
            return alias
    return family(d)


def save(data, name, precision='%.10g'):
    df = pd.DataFrame(data)
    path = RES/(name+'.csv')
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.part')
    df.to_csv(tmp, index=False, float_format=precision, lineterminator='\n')
    tmp.replace(path)
    return df


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode()+a.tobytes()).hexdigest()


def cases(x):
    # Duplicates after the actual chosen numerical projection affect an estimator too.
    return np.array([hashlib.sha256(np.round(row.astype(float), 7).tobytes()).hexdigest()
                     for row in x])


def normalize_shape(x, nchan=24, width=2048):
    if x.ndim == 2:
        x = x[:,None,:]
    if x.shape[1] > nchan:
        x = x[:,np.linspace(0,x.shape[1]-1,nchan,dtype=int),:]
    if x.shape[-1] > width:
        x = x[:,:,np.linspace(0,x.shape[-1]-1,width,dtype=int)]
    if x.shape[-1] < 10:
        t = np.arange(x.shape[-1])
        x = np.array([[np.interp(np.linspace(0,t[-1],16),t,b) for b in a] for a in x])
    x = np.ascontiguousarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('invalid series')
    return x


@functools.lru_cache(None)
def _path(pool, d, split):
    row = pd.read_csv(RES/(pool+'_files.csv')).set_index('file').loc[d+'_'+split+'.ts']
    path = CACHE/row.name
    if hashes(path)[0] != row.sha256:
        raise ValueError('wrong input '+row.name)
    return path


def lines(p):
    in_data = False
    with p.open(encoding='latin1') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if not in_data:
                if line.lower().startswith('@data'):
                    in_data = True
                continue
            yield line.rsplit(':',1)
    if not in_data:
        raise ValueError('missing @data')


def new(d, split='TRAIN', nchan=24, width=2048):
    """Reads per-example features. Only TRAIN returns labels."""
    pool = OTHER.get(d,'reserve' if d in POOLS['reserve'] else 'extra')
    p = _path(pool,d,split)
    a, b = [], []
    missing = 0
    for row, label in lines(p):
        cols = row.split(':')
        if not a:
            c = len(cols)
            cols_ix = np.linspace(0, c-1, min(nchan,c), dtype=int)
            length = cols[0].count(',')+1
            ix = np.linspace(0,length-1,min(length,width),dtype=int)
        assert c == len(cols)
        x = []
        for j in cols_ix:
            z = np.fromstring(cols[j].replace('?','nan'), sep=',')
            assert len(z) == length
            good = np.isfinite(z)
            if not good.all():
                missing += (~good).sum()
                z = np.interp(np.arange(length),np.flatnonzero(good),z[good]) if good.any() else np.zeros(length)
            x.append(z[ix])
        a.append(np.stack(x))
        if split == 'TRAIN':
            b.append(label.strip().lower())
    X = normalize_shape(np.stack(a), nchan, width)
    return X, (np.array(b) if split=='TRAIN' else None), dict(channels=c,length=length,imputed=missing)


def truth(d):
    assert d in OTHER
    return np.array([s.strip().lower() for _,s in lines(_path(OTHER[d],d,'TEST'))])


@functools.lru_cache(None)
def training_loaders():
    return dict(archive())


def dev(d):
    if d not in DEVELOPMENT:
        raise ValueError('not a development task')
    if d in POOLS['extra'] or d in POOLS['reserve']:
        x,y,meta = new(d)
    elif d in inputs.TASKS or d in inputs.L:
        x,y,_ = raw(d,'TRAIN','sources' if d in inputs.TASKS else 'l_sources')
    else:
        x,y = training_loaders()[d]()
    assert len(x) == len(y)
    return normalize_shape(x),np.array(y)


def split(x,y,seed,n=144,q=96):
    """Stratify source TRAIN only, excluding exact duplicates across the boundary."""
    rng = np.random.default_rng(seed)
    _, first = np.unique(cases(x),return_index=True)
    first = np.sort(first)
    fit, val = [],[]
    for c in np.unique(y[first]):
        ix = rng.permutation(first[y[first]==c])
        m = max(1,round(.25*len(ix))) if len(ix)>1 else 0
        fit.append(ix[m:])
        val.append(ix[:m])
    def take(a,count):
        index = [v for row in itertools.zip_longest(*a) for v in row if v is not None]
        return rng.permutation(np.array(index[:count], dtype=int))
    i,j = take(fit,n),take(val,q)
    assert len(i) and len(j) and set(y[i]) >= set(y[j]) and not set(i)&set(j)
    return i,j


def internal(d,seed=1201):
    x,y = dev(d)
    i,j = split(x,y,seed)
    Y = labels(y[i])
    return x[i],Y,x[j],np.searchsorted(np.unique(y[i]),y[j]),dict(
        dataset=d,group=origin(d),seed=seed,rows=len(x),fit=len(i),validation=len(j),
        classes=Y.shape[1],channels=x.shape[1],length=x.shape[-1],
        fit_hash=digest(i),validation_hash=digest(j))


def describe():
    df = save([dict(dataset=d,group=origin(d),pool=OTHER.get(d,'development')) for d in DEVELOPMENT+list(OTHER)],
              'datasets')
    print(df.groupby('pool')['group'].agg(['size','nunique']))
    print('dev intersections', {k:sorted(set(df[df.pool==k].group)&set(df[df.pool=='development'].group))
                              for k in POOLS if k != 'extra'})


if __name__ == '__main__':
    describe()
