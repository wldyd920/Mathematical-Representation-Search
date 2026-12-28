"""Shared, versioned I/O. No test-label routines in this module."""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path(os.environ.get("MRS_WORK", Path(tempfile.gettempdir()) / "mrs-19-25"))
OUT = ROOT / "results" / "19-25"
MV = "adc21c11e42c32ab981f7edb2b0d45e1a38f812a"
MV_URL = "https://raw.githubusercontent.com/aeon-toolkit/multiverse/" + MV + "/"
WORK.mkdir(exist_ok=True, parents=True)
os.environ.setdefault("NUMBA_CACHE_DIR",str(WORK/"numba"))
sys.dont_write_bytecode = True
for key in ("MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key] = "1"


def digest(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def shafile(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def seedof(key):
    return int(digest(str(key))[:8], 16)


def save(key, rows):
    df = pd.DataFrame(rows)
    path = OUT / (str(key) + ".csv")
    path.parent.mkdir(exist_ok=True, parents=True)
    dest = path.with_suffix(".part")
    df.to_csv(dest, float_format="%.12g", lineterminator="\n", index=False)
    dest.replace(path)
    return df


def table(key):
    return pd.read_csv(OUT / (str(key) + ".csv"), keep_default_na=False)


def get_file(name, url, sha=None, size=None):
    import requests
    path = WORK / name
    path.parent.mkdir(exist_ok=True, parents=True)
    def ok(f):
        return f.exists() and (not size or f.stat().st_size == size) and (
            not sha or shafile(f) == sha)
    if ok(path):
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    for retry in range(5):
        try:
            with requests.get(url, stream=True, timeout=(20, 100)) as r:
                r.raise_for_status()
                with tmp.open("wb") as out:
                    for chunk in r.iter_content(2**20):
                        out.write(chunk)
            if not ok(tmp):
                raise ValueError("failed verification: "+name)
            tmp.replace(path)
            return path
        except (ValueError, requests.RequestException):
            if retry == 4:
                raise
            time.sleep(2**retry)


def legacy():
    sys.path.insert(0, str(ROOT/"src/mrs"))
    import tasks
    return tasks
