"""Obtain public benchmark files into a local cache. No raw data in Git."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import tempfile
import time
import csv
import requests

OUT = Path(__file__).resolve().parents[2] / "results" / "phase03"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path(tempfile.gettempdir()) / "mrs-public-phase03-v1"
SERIES = dict(GunPoint=11191244, ItalyPowerDemand=11197656, Coffee=11186266,
              TwoLeadECG=11198352, ECG200=11186675, ECGFiveDays=11186702,
              Trace=11198344, Lightning7=11197706, FordA=11191164,
              SonyAIBORobotSurface1=11198277, SonyAIBORobotSurface2=11198290,
              Wafer=11198387, MoteStrain=11197817, PowerCons=11197948,
              OliveOil=11197843, Beef=11185190)
UCI = {"car": "19/car+evaluation", "credit":"27/credit+approval",
       "balance":"12/balance+scale","banknote":"267/banknote+authentication",
       "ttt":"101/tic+tac+toe+endgame","dow":"312/dow+jones+index"}


def items():
    for name,rid in SERIES.items():
        for split in ["TRAIN","TEST"]:
            fn = f"{name}_{split}.ts"
            yield fn, f"https://zenodo.org/records/{rid}/files/{fn}"
    for name,suffix in UCI.items():
        yield name+".zip", f"https://archive.ics.uci.edu/static/public/{suffix}.zip"
    base = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    yield "mnist.npz",base+"mnist.npz"
    for prefix in ("train","t10k"):
        for suffix in ("images-idx3-ubyte.gz","labels-idx1-ubyte.gz"):
            fn = prefix+"-"+suffix
            yield fn,base+fn


def fetch(item):
    fn,url = item
    file = CACHE/fn
    if file.exists():
        data = file.read_bytes()
    else:
        for attempt in range(3):
            try:
                address = url
                if fn.endswith(".ts") and attempt==1:
                    address = url.replace("/records/","/api/records/")+"/content"
                r = requests.get(address,timeout=45)
                r.raise_for_status()
                data = r.content
                if fn.endswith(".ts"):
                    assert b"@data" in data.lower()
                elif fn.endswith(".gz"):
                    assert data[:2]==b"\x1f\x8b"
                else:
                    assert data[:2]==b"PK"
                file.write_bytes(data)
                break
            except (AssertionError,requests.RequestException) as exc:
                if attempt==2:
                    print("Unavailable",fn,str(exc)[:100],flush=True)
                    return None
                time.sleep(1+attempt)
    return dict(file=fn,url=url,bytes=len(data),sha256=sha256(data).hexdigest())


def prepare(files=items, filename="sources.csv"):
    CACHE.mkdir(exist_ok=True)
    manifest = OUT/filename
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(fetch,files()))
    print("Public files ready",sum(bool(row) for row in rows),"/",len(rows),flush=True)
    if None in rows:
        raise RuntimeError("Incomplete cache")
    if manifest.exists():
        with manifest.open(encoding="utf8") as f:
            expected = {r["file"]:r["sha256"] for r in csv.DictReader(f)}
        if expected != {r["file"]:r["sha256"] for r in rows}:
            raise RuntimeError("Benchmark version mismatch")
    else:
        with manifest.open("w",newline="",encoding="utf8") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    prepare()
