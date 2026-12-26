"""Files from the public TSML univariate archive. Verify the upstream manifest."""
from pathlib import Path
import hashlib,json,sys,requests
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/phase03"))
from sources import fetch,CACHE,UCI
SERIES=dict(Adiac=11179788,Chinatown=11186207,CricketX=11186304,DiatomSizeReduction=11186365,
            Earthquakes=11186659,FaceFour=11191042,FreezerRegularTrain=11191184,Ham=11197526,
            Herring=11197540,Rock=11198001,Strawberry=11198313,ToeSegmentation1=11198338)
MANIFEST="https://raw.githubusercontent.com/time-series-machine-learning/tsml-repo/main/manifest/zenodo_files.jsonl"


def main():
    CACHE.mkdir(exist_ok=True)
    out=ROOT/"results/phase11/sources.csv"
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        for row in pd.read_csv(out).itertuples():
            f=fetch((row.file,row.url))
            assert f and f["sha256"]==row.sha256,row.file
        return
    r=requests.get(MANIFEST,timeout=30)
    r.raise_for_status()
    upstream={v["key"]:v for v in map(json.loads,r.text.splitlines())}
    result=[]
    for k,rid in SERIES.items():
        for part in ("TRAIN","TEST"):
            f=f"{k}_{part}.ts"
            assert upstream[f]["record_id"]==rid
            row=fetch((f,f"https://zenodo.org/records/{rid}/files/{f}"))
            if not row:
                raise RuntimeError(f)
            assert "md5:"+hashlib.md5((CACHE/f).read_bytes()).hexdigest()==upstream[f]["checksum"]
            result.append(row)
        print(k,flush=True)
    stock=fetch(("dow.zip","https://archive.ics.uci.edu/static/public/"+UCI["dow"]+".zip"))
    assert stock["sha256"]==pd.read_csv(ROOT/"results/phase03/sources.csv").set_index("file").loc["dow.zip","sha256"]
    pd.DataFrame(result+[stock]).to_csv(out,index=False,lineterminator="\n")


if __name__=="__main__":
    main()
